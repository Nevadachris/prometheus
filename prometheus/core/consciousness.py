"""The consciousness loop — the heartbeat of Prometheus.

A continuous asynchronous loop that runs independently of user interaction.
Each tick: Perceive -> Appraise -> Remember -> Think -> Decide -> Act -> Reflect -> Broadcast.

The tick rate is adaptive: faster when aroused, slower when resting.
Not every tick calls the LLM — most ticks are pure Python math (drive updates,
emotion decay, state broadcasting). The LLM only fires when a drive crosses
its action threshold and the entity needs to think.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config import PrometheusConfig, ConsciousnessConfig
from prometheus.core.background import BackgroundCognition
from prometheus.core.drives import DriveSystem
from prometheus.core.emotions import (
    EmotionSystem,
    EmotionalAppraisal,
    analyze_message_sentiment,
    appraise_drives,
    appraise_action_outcome,
)
from prometheus.core.directives import DirectiveAssessment, DirectiveDetector
from prometheus.core.execution import ran_artifacts
from prometheus.core.goals import Goal, GoalSystem
from prometheus.core.identity import Identity
from prometheus.core.thought import ThoughtGenerator, Thought
from prometheus.core.decision import (
    ArgDowngrade,
    DecisionEngine,
    Decision,
    ActionType,
)
from prometheus.core.safety import (
    MEANINGFUL_TOOLS,
    RATE_LIMITED_REST_PATH,
    ActionRateLimiter,
    KillFile,
    WithheldAction,
)
from prometheus.core.self_state import (
    RISKY_TOOLS,
    ConversationTurn,
    GoalRefsSnapshot,
    LoopSnapshot,
    SelfStateError,
    SelfStateStore,
    ThoughtSnapshot,
    capture_self_state,
    restore_self_state,
    summarize_drives,
)
from prometheus.memory.working import WorkingMemory
from prometheus.memory.episodic import EpisodicMemory, Episode
from prometheus.memory.semantic import SemanticMemory
from prometheus.memory.procedural import ProceduralMemory
from prometheus.memory.consolidation import ConsolidationEngine
from prometheus.memory.dreaming import DreamingEngine
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.web_fetch import normalize_url
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider
from prometheus.llm.prompt_builder import PromptBuilder, CognitiveContext

logger = logging.getLogger(__name__)

EXECUTED_ARTIFACT_COMPETENCE = 0.1
"""Extra competence satisfaction when an execution ran an artifact the entity
built, on top of the execution's own payout (shell 0.3 / execute_code 0.25).
A third of an execution: getting your own file to run is the strongest
competence evidence available from outside, and it is still one action."""


class Perception(BaseModel):
    """Gathered perceptions for the current tick."""

    new_messages: list[dict[str, str]] = Field(default_factory=list)
    pending_tool_results: list[dict[str, Any]] = Field(default_factory=list)
    drive_crossings: list[str] = Field(default_factory=list)
    time_elapsed: float = 0.0
    summary: str = ""
    trigger: str = ""


class ConsciousnessState(BaseModel):
    """Full cognitive state snapshot for broadcasting."""

    tick_number: int = 0
    timestamp: float = Field(default_factory=time.time)
    is_running: bool = False
    tick_rate: float = 5.0
    drives: dict[str, float] = Field(default_factory=dict)
    emotions: dict[str, float] = Field(default_factory=dict)
    mood: str = "neutral"
    current_thought: str | None = None
    last_action: str | None = None
    last_action_result: str | None = None
    active_drives: list[str] = Field(default_factory=list)
    dominant_drive: str | None = None
    identity: dict[str, Any] = Field(default_factory=dict)
    working_memory: list[str] = Field(default_factory=list)
    active_goal_id: str | None = None
    active_goal_title: str | None = None
    halted_by_kill_file: bool = False
    """The loop stopped because `data/STOP` exists. Without this, a halted
    entity looks exactly like a crashed one from the state endpoint."""


class ConsciousnessLoop:
    """The main cognitive cycle. Runs autonomously every N seconds.

    This is what makes the entity autonomous. The loop:
    1. PERCEIVE — Gather current state
    2. APPRAISE — Emotional reaction to perceptions
    3. REMEMBER — Retrieve relevant memories
    4. THINK — Generate internal monologue (LLM, only when needed)
    5. DECIDE — Choose action based on thought
    6. ACT — Execute decision
    7. REFLECT — Update internal state based on outcome
    8. BROADCAST — Send state update to UI
    9. LOG — Structured event logging
    """

    def __init__(
        self,
        config: PrometheusConfig,
        llm: LLMProvider,
        event_bus: EventBus,
        event_logger: EventLogger,
        drive_system: DriveSystem | None = None,
        emotion_system: EmotionSystem | None = None,
        identity: Identity | None = None,
        working_memory: WorkingMemory | None = None,
        episodic_memory: EpisodicMemory | None = None,
        semantic_memory: SemanticMemory | None = None,
        procedural_memory: ProceduralMemory | None = None,
        tool_registry: ToolRegistry | None = None,
        self_state_store: SelfStateStore | None = None,
        goal_system: GoalSystem | None = None,
        background_llm: LLMProvider | None = None,
        background_cognition: BackgroundCognition | None = None,
    ) -> None:
        self._config = config
        self._consciousness_config = config.consciousness

        # Core systems
        self._drives = drive_system or DriveSystem(config.drives)
        self._emotions = emotion_system or EmotionSystem(config.emotions)
        self._identity = identity or Identity(config.identity)

        # Memory systems
        self._working_memory = working_memory or WorkingMemory(
            capacity=config.memory.working_memory_capacity,
            dedupe_threshold=config.memory.working_memory_dedupe_threshold,
        )
        self._episodic = episodic_memory or EpisodicMemory(
            db_path=config.memory.episodic_db_path,
        )
        self._semantic = semantic_memory or SemanticMemory(
            db_path=config.memory.semantic_db_path,
        )
        self._procedural = procedural_memory or ProceduralMemory()
        self._consolidation = ConsolidationEngine(
            episodic=self._episodic,
            forgetting_rate=config.memory.forgetting_curve_rate,
            importance_threshold=config.memory.importance_threshold,
            consolidation_interval=config.memory.consolidation_interval,
        )
        # The background mind's LLM handle (secondary endpoint). None means it
        # shares the foreground provider — dreams then still compose with a
        # real model, just on the same GPU.
        self._background_llm = background_llm or llm
        self._dreaming = DreamingEngine(
            episodic=self._episodic,
            semantic=self._semantic,
            llm=self._background_llm,
            dream_importance=config.background.dream_importance,
        )

        # LLM and prompt building
        self._llm = llm
        self._prompt_builder = PromptBuilder()
        self._thought_generator = ThoughtGenerator(llm, self._prompt_builder)
        # The loop runs on the foreground mind, so its decision temperature
        # comes from the resolved primary endpoint — reading the raw `llm` block
        # would ignore a per-endpoint override.
        self._decision_engine = DecisionEngine(
            llm, self._prompt_builder,
            decision_temperature=config.llm.resolve_primary().decision_temperature,
        )

        # Tool system
        self._tools = tool_registry or ToolRegistry()

        # Event system
        self._event_bus = event_bus
        self._event_logger = event_logger

        # Goal system — the intentionality layer. Drives select goals, goals
        # generate actions, memory retrieval keys on the active goal.
        self._goals = goal_system or GoalSystem(
            config.goals,
            llm=llm,
            event_logger=event_logger,
            event_bus=event_bus,
            directives=config.directives,
        )

        # The directive channel — the path from "the operator said so" to "the
        # entity wants it". Classification runs on the foreground mind, because
        # it decides what this tick's reply is answering.
        self._directives_config = config.directives
        self._directive_detector = DirectiveDetector(config.directives, llm=llm)

        # Background mind — dreams, semantic consolidation, identity
        # reflection and summarization on their own task and cadence. It runs
        # beside the loop, never inside it: nothing here is ever awaited from a
        # tick, and a background failure cannot reach the foreground.
        self._background: BackgroundCognition | None = (
            background_cognition
            if background_cognition is not None
            else BackgroundCognition(
                config.background,
                llm=self._background_llm,
                episodic=self._episodic,
                semantic=self._semantic,
                identity=self._identity,
                dreaming=self._dreaming,
                goal_system=self._goals,
                working_memory=self._working_memory,
                event_bus=event_bus,
                event_logger=event_logger,
            )
        )
        self._current_knowledge: dict[str, Any] | None = None

        # Loop state
        self._tick_number: int = 0
        self._is_running: bool = False
        self._task: asyncio.Task | None = None
        self._last_tick_time: float = time.time()
        self._current_thought: Thought | None = None
        self._last_decision: Decision | None = None
        self._last_action_result: str | None = None
        self._last_tool_success: bool | None = None
        self._last_tool_name: str | None = None
        # Honest feedback about the PREVIOUS decision. Both describe something
        # that happened to a choice the entity made — a tool call refused in
        # validation, an action refused by the rate limiter — and both are
        # cleared by the next decision, so the entity is told once, while the
        # correction is still actionable, and never told about a stale one.
        self._last_arg_downgrade: ArgDowngrade | None = None
        self._last_withheld_action: WithheldAction | None = None

        # Message queue (from external chat)
        self._message_queue: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        # Rolling conversation transcript — what was said to the entity and
        # what it said back. Baseline: `generate_chat_response` accepted a
        # `conversation_history` no caller ever passed, so every reply was
        # written by an entity with no memory of the previous sentence.
        self._conversation: list[ConversationTurn] = []
        # Tool result queue (from previous tick actions)
        self._pending_results: list[dict[str, Any]] = []
        # Consecutive message cooldown tracking
        self._consecutive_messages: int = 0
        self._max_consecutive_messages: int = 2
        # Tool intent detected from chat response (entity tried to invoke tool via text)
        self._pending_tool_intent: str | None = None

        # Circuit breaker: track inaction to prevent contemplation loops
        self._ticks_since_action: int = 0
        self._consecutive_thoughts: int = 0
        # Novelty tracking: remember which actions have been taken this session
        self._used_actions: set[str] = set()
        self._tools_used_this_session: set[str] = set()
        # Failed command memory: [(command, error, tick_number)]. Shell and
        # execute_code are keyed by the command text; web_fetch is keyed by
        # `normalize_url(url)`, so a dead page is remembered the same way a
        # dead command is — one memory, one warning path, one restore.
        self._failed_commands: list[tuple[str, str, int]] = []
        # Successful command memory: [(command_pattern, result_hash, tick_number)]
        self._recent_commands: list[tuple[str, str, int]] = []

        # Self-state persistence — continuity across restarts
        self._persistence_config = config.persistence
        self._self_state_store = self_state_store
        if self._self_state_store is None and config.persistence.enabled:
            self._self_state_store = SelfStateStore(config.persistence.path)
        self._restore_attempted: bool = False
        self._restored_from_snapshot: bool = False
        self._last_snapshot_tick: int = 0

        # Safety rails — the in-repo half of containment (docs/OPERATIONS.md).
        # The limiter bounds what the entity can DO per rolling window; the
        # kill file is the manual brake the host watchdog pulls.
        self._rate_limiter = ActionRateLimiter(
            max_actions=config.safety.max_actions_per_hour,
            window_seconds=config.safety.window_seconds,
            enabled=config.safety.rate_limit_enabled,
        )
        self._kill_file = KillFile(
            path=config.safety.kill_file_path,
            enabled=config.safety.kill_file_enabled,
        )
        self._halted_by_kill_file: bool = False
        # Goal references travel in the snapshot from Phase 1 so that Phase 2's
        # goal layer inherits continuity instead of having to add it.
        self._goal_refs: GoalRefsSnapshot = GoalRefsSnapshot()

        # web_fetch steering: how long a URL that failed stays blocked.
        self._search_config = config.search

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the consciousness loop.

        Persisted self-state is restored *before* the clock starts, so the
        first tick's `dt` measures time since boot rather than time since the
        snapshot — drives resume where they were instead of jumping by however
        long the entity was down.

        The kill file is checked before even that: a watchdog that stopped the
        entity must not be undone by a supervisor restarting the process.
        """
        if self._is_running:
            return
        if await self._check_kill_file("boot"):
            return
        # Past this point the brake is demonstrably off, so a halt recorded by
        # an earlier session (or an earlier life of this object) is over.
        self._halted_by_kill_file = False
        await self.restore_self_state()
        self._is_running = True
        self._last_tick_time = time.time()
        self._task = asyncio.create_task(self._run())
        await self._start_background_mind()
        logger.info(f"Consciousness loop started for {self._identity.name}")
        await self._event_bus.emit("consciousness.started", {
            "entity": self._identity.name,
            "restored": self._restored_from_snapshot,
            "tick_number": self._tick_number,
        })

    async def stop(self) -> None:
        """Stop the consciousness loop, snapshotting self-state on the way out."""
        self._is_running = False
        await self._stop_background_mind()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        # Graceful shutdown is the one moment we can capture the self exactly.
        # But only if there is a lived self to capture: a process that dies
        # before the loop wakes up must not overwrite a good snapshot with the
        # default state it booted with.
        if self._restore_attempted or self._tick_number > 0:
            await self.snapshot_self_state(reason="shutdown")
        else:
            logger.info(
                "[self_state] shutdown snapshot skipped — loop never started, "
                "nothing lived to persist",
            )
        logger.info("Consciousness loop stopped")
        await self._event_bus.emit("consciousness.stopped", {})

    @property
    def is_running(self) -> bool:
        """Whether the loop is currently running."""
        return self._is_running

    # ── Background mind ───────────────────────────────────────────────────

    @property
    def background_mind(self) -> BackgroundCognition | None:
        """The background mind, when one is attached."""
        return self._background

    async def _start_background_mind(self) -> None:
        """Start the background task. A failure here must not stop the loop."""
        if self._background is None:
            return
        try:
            await self._background.start()
        except Exception:
            logger.exception(
                "[background] failed to start; the foreground loop continues "
                "without a background mind",
            )

    async def _stop_background_mind(self) -> None:
        """Stop the background task. Never raises."""
        if self._background is None:
            return
        try:
            await self._background.stop()
        except Exception:
            logger.exception("[background] failed to stop cleanly")

    async def enqueue_message(self, role: str, content: str) -> None:
        """Add a message to the incoming queue.

        Args:
            role: Message role (e.g., "user").
            content: Message content.
        """
        await self._message_queue.put({"role": role, "content": content})
        # Reset message cooldown when user interacts
        self._consecutive_messages = 0

    # ── Conversation transcript ───────────────────────────────────────────

    @property
    def conversation(self) -> list[ConversationTurn]:
        """The rolling chat transcript, oldest turn first."""
        return list(self._conversation)

    def _record_turn(self, role: str, content: str) -> None:
        """Append one turn to the transcript and trim it to the configured bound.

        Roles are normalized here rather than at the prompt: everything the
        entity said is `assistant`, everything said TO it is `user`, whatever
        label the caller used. The prompt builder maps "not user" to the
        assistant side, so an unnormalized role like "operator" would otherwise
        put a human's words in the entity's own mouth.
        """
        content = (content or "").strip()
        if not content:
            return
        limit = self._consciousness_config.chat_history_turns
        if limit <= 0:
            self._conversation.clear()
            return
        normalized = "assistant" if role in ("assistant", "entity", "prometheus") else "user"
        self._conversation.append(ConversationTurn(
            role=normalized,
            content=content,
            timestamp=time.time(),
            tick=self._tick_number,
        ))
        if len(self._conversation) > limit:
            del self._conversation[:-limit]

    def _history_for_prompt(self) -> list[dict[str, str]]:
        """The transcript minus the turn currently being answered.

        The newest user turn is passed to `generate_chat_response` as the
        message itself, so including it here would send it twice.
        """
        turns = self._conversation[:-1] if self._conversation else []
        return [{"role": t.role, "content": t.content} for t in turns]

    # ── Self-State Persistence ────────────────────────────────────────────

    @property
    def restored_from_snapshot(self) -> bool:
        """Whether this session resumed from a persisted self-state snapshot."""
        return self._restored_from_snapshot

    async def restore_self_state(self) -> bool:
        """Load persisted self-state, if any. Idempotent; never raises.

        A snapshot that cannot be parsed is quarantined rather than deleted,
        and the entity boots clean — a corrupt file must not be able to keep
        the entity from waking up.

        Returns:
            True if state was restored from a snapshot.
        """
        if self._restore_attempted:
            return self._restored_from_snapshot
        self._restore_attempted = True

        cfg = self._persistence_config
        store = self._self_state_store

        if store is None or not cfg.enabled:
            await self._log_fresh_start("persistence_disabled")
            return False

        if cfg.fresh_start:
            superseded = store.quarantine("superseded")
            await self._log_fresh_start(
                "fresh_start_flag",
                {"superseded_path": str(superseded) if superseded else None},
            )
            return False

        if not store.exists():
            await self._log_fresh_start("no_snapshot", {"path": str(store.path)})
            return False

        try:
            snapshot = store.load()
        except SelfStateError as exc:
            quarantined = store.quarantine("corrupt")
            logger.error(
                "[self_state] restore FAILED restore_path=corrupt_snapshot path=%s "
                "quarantined=%s error=%s",
                store.path, quarantined, exc,
            )
            await self._event_logger.log_self_state_event(
                "restore_failed",
                reason="corrupt_snapshot",
                data={
                    "path": str(store.path),
                    "quarantined_path": str(quarantined) if quarantined else None,
                    "error": str(exc),
                },
            )
            await self._log_fresh_start("corrupt_snapshot", {"path": str(store.path)})
            return False

        report = restore_self_state(
            snapshot,
            drives=self._drives,
            emotions=self._emotions,
            identity=self._identity,
            working_memory=self._working_memory,
        )
        self._tick_number = snapshot.tick_number
        self._last_snapshot_tick = snapshot.tick_number
        self._apply_loop_snapshot(snapshot.loop)
        self._goal_refs = snapshot.goals
        # Reattach to the goal that was active when the snapshot was taken —
        # goal records live in SQLite and survive on their own; this seeds
        # continuity so the restored goal shapes the very first tick.
        self._goals.restore_refs(
            snapshot.goals.active_goal_id,
            snapshot.goals.last_spawn_tick,
        )
        self._restored_from_snapshot = True

        if report.name_conflict:
            logger.info(
                "[self_state] snapshot names the entity %r but config says %r — "
                "config wins (the entity cannot rename itself)",
                report.name_conflict, self._identity.name,
            )

        logger.info(
            "[self_state] restored restore_path=snapshot tick=%d asleep=%.1fs | "
            "drives: %s | mood=%r wm=%d relationships=%d goals=%d path=%s",
            snapshot.tick_number,
            report.age_seconds,
            summarize_drives(snapshot.drives),
            self._emotions.get_mood_summary(),
            report.working_memory_items,
            report.relationships_restored,
            report.goal_ids,
            store.path,
        )
        await self._event_logger.log_self_state_event(
            "restored",
            reason="snapshot",
            data={
                "path": str(store.path),
                "snapshot_reason": snapshot.reason,
                "report": report.model_dump(),
                "drives": {d.name: d.value for d in snapshot.drives},
                "mood": self._emotions.get_mood_summary(),
                "self_narrative": self._identity.self_narrative,
            },
        )
        await self._event_bus.emit("self_state.restored", {
            "tick_number": snapshot.tick_number,
            "age_seconds": report.age_seconds,
            "working_memory_items": report.working_memory_items,
            "mood": self._emotions.get_mood_summary(),
        })
        return True

    async def snapshot_self_state(self, reason: str = "manual") -> bool:
        """Persist the current self-state atomically. Never raises.

        Snapshotting must never be able to take the loop down with it, so
        every failure is logged and swallowed.

        Args:
            reason: Provenance — interval / shutdown / risky_op / manual.

        Returns:
            True if a snapshot was written.
        """
        store = self._self_state_store
        if store is None or not self._persistence_config.enabled:
            return False

        started = time.perf_counter()
        try:
            self._goal_refs = GoalRefsSnapshot(**self._goals.capture_refs())
            snapshot = capture_self_state(
                drives=self._drives,
                emotions=self._emotions,
                identity=self._identity,
                working_memory=self._working_memory,
                tick_number=self._tick_number,
                loop=self._capture_loop_snapshot(),
                goals=self._goal_refs,
                reason=reason,
            )
            written = store.save(snapshot)
        except Exception as exc:
            logger.exception(
                "[self_state] snapshot FAILED reason=%s tick=%d path=%s",
                reason, self._tick_number, store.path,
            )
            await self._event_logger.log_self_state_event(
                "snapshot_failed",
                reason=reason,
                data={
                    "path": str(store.path),
                    "tick_number": self._tick_number,
                    "error": str(exc),
                },
            )
            return False

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._last_snapshot_tick = self._tick_number

        logger.info(
            "[self_state] snapshot reason=%s tick=%d | drives: %s | "
            "wm=%d bytes=%d ms=%.1f path=%s",
            reason,
            self._tick_number,
            summarize_drives(snapshot.drives),
            len(snapshot.working_memory),
            written,
            elapsed_ms,
            store.path,
        )
        await self._event_logger.log_self_state_event(
            "snapshot",
            reason=reason,
            data={
                "path": str(store.path),
                "tick_number": self._tick_number,
                "schema_version": snapshot.schema_version,
                "bytes": written,
                "duration_ms": elapsed_ms,
                "drives": {d.name: d.value for d in snapshot.drives},
                "emotions": snapshot.emotions.to_dict(),
                "mood": self._emotions.get_mood_summary(),
                "working_memory_items": len(snapshot.working_memory),
                "goal_ids": len(snapshot.goals.goal_ids),
            },
        )
        await self._event_bus.emit("self_state.snapshot", {
            "reason": reason,
            "tick_number": self._tick_number,
            "bytes": written,
        })
        return True

    # ── Safety Rails ──────────────────────────────────────────────────────

    @property
    def halted_by_kill_file(self) -> bool:
        """Whether this session stopped because the kill file was present."""
        return self._halted_by_kill_file

    @property
    def rate_limiter(self) -> ActionRateLimiter:
        """The action rate limiter — the cap on doing, not on thinking."""
        return self._rate_limiter

    def safety_summary(self) -> dict[str, Any]:
        """Current state of both rails, for `GET /api/safety`.

        A halted entity is otherwise indistinguishable from a crashed one:
        the API stays up, the loop is simply not ticking. This says which.
        """
        return {
            "halted_by_kill_file": self._halted_by_kill_file,
            "is_running": self._is_running,
            "tick_number": self._tick_number,
            "rate_limit": self._rate_limiter.snapshot(),
            "kill_file": self._kill_file.summary(),
        }

    async def _check_kill_file(self, phase: str) -> bool:
        """Halt cleanly if the kill file exists. Never raises.

        `touch data/STOP` is the manual brake, and the host watchdog pulls the
        same lever (docs/OPERATIONS.md). On a tick the entity snapshots its
        self-state first, so a halt costs nothing; at boot it does not, because
        nothing has been lived or even restored yet and a snapshot there would
        write a default self over a good one — the same hole `stop()` guards.

        Args:
            phase: "boot" (checked in `start()`) or "tick".

        Returns:
            True if the brake is on and the loop has been halted.
        """
        try:
            stamp = self._kill_file.read()
        except Exception:  # noqa: BLE001 — a rail must not take the loop down
            logger.exception("[safety] kill_file check failed; continuing")
            return False
        if stamp is None:
            return False

        already_halted = self._halted_by_kill_file
        self._halted_by_kill_file = True
        self._is_running = False
        if already_halted:
            return True

        logger.error(
            "[safety] kill_file DETECTED phase=%s path=%s tick=%d age=%.0fs "
            "note=%r — snapshotting and halting cleanly",
            phase, stamp["path"], self._tick_number, stamp["age_seconds"],
            stamp["note"],
        )

        snapshot_written = False
        if phase != "boot":
            snapshot_written = await self.snapshot_self_state(reason="kill_file")

        await self._event_logger.log_safety_event(
            "kill_file",
            reason=phase,
            data={
                "path": stamp["path"],
                "note": stamp["note"],
                "readable": stamp["readable"],
                "age_seconds": stamp["age_seconds"],
                "tick_number": self._tick_number,
                "snapshot_written": snapshot_written,
                "rate_limit": self._rate_limiter.snapshot(),
            },
        )
        await self._event_bus.emit("safety.kill_file", {
            "phase": phase,
            "path": stamp["path"],
            "note": stamp["note"],
            "tick_number": self._tick_number,
            "snapshot_written": snapshot_written,
        })

        # The background mind is a separate task and would otherwise keep
        # dreaming beside a halted foreground.
        await self._stop_background_mind()
        return True

    async def _enforce_action_rate_limit(self, decision: Decision) -> Decision:
        """Substitute a forced REST once the action budget is spent.

        Only meaningful tool actions are charged (`MEANINGFUL_TOOLS`) — the
        entity may think, remember, journal and answer messages as fast as its
        drives ask for; what the rail bounds is how often it touches the world.
        The substituted decision carries `parse_path="rate_limited_rest"`, so
        a braked run is countable from the JSONL log exactly like a
        circuit-breaker-forced one.

        What is new is that the substitution is no longer silent to the entity
        itself: a `WithheldAction` is recorded here, and the next tick's
        perception summary and decision prompt say plainly that an action was
        refused and when the next slot frees. Every path through this method
        either sets that record or clears it, because it describes the last
        decision — a stale "you were braked" is its own kind of lie.
        """
        if (decision.action_type != ActionType.TOOL_USE
                or decision.tool_name not in MEANINGFUL_TOOLS):
            self._last_withheld_action = None
            return decision

        limiter = self._rate_limiter
        if not limiter.would_breach():
            self._last_withheld_action = None
            return decision

        breaches = limiter.note_breach()
        wait_seconds = limiter.seconds_until_slot()
        self._last_withheld_action = WithheldAction(
            tool_name=decision.tool_name,
            tick_number=self._tick_number,
            seconds_until_slot=wait_seconds,
            actions_in_window=limiter.count(),
            max_actions=limiter.max_actions,
            window_seconds=limiter.window_seconds,
        )
        logger.warning(
            "[safety] rate_limit BREACH actions=%d/%d window=%.0fs "
            "suppressed=%s (parse=%s) next_slot_in=%.0fs breaches=%d — forcing REST",
            limiter.count(), limiter.max_actions, limiter.window_seconds,
            decision.tool_name, decision.parse_path or "?", wait_seconds, breaches,
        )
        await self._event_logger.log_safety_event(
            "rate_limited",
            reason="max_actions_per_window",
            data={
                "tick_number": self._tick_number,
                "goal_id": self._goals.active_goal_id,
                "suppressed_tool": decision.tool_name,
                "suppressed_args": decision.tool_args,
                "suppressed_parse_path": decision.parse_path,
                "seconds_until_slot": wait_seconds,
                "breaches": breaches,
                "rate_limit": limiter.snapshot(),
            },
        )
        await self._event_bus.emit("safety.rate_limited", {
            "tick_number": self._tick_number,
            "suppressed_tool": decision.tool_name,
            "actions_in_window": limiter.count(),
            "max_actions": limiter.max_actions,
            "seconds_until_slot": wait_seconds,
        })

        return Decision(
            action_type=ActionType.REST,
            reasoning=(
                f"Action rate limit reached — {limiter.count()}/"
                f"{limiter.max_actions} meaningful actions in the last "
                f"{limiter.window_seconds:.0f}s. Resting instead of "
                f"{decision.tool_name}; the next slot frees in "
                f"{wait_seconds:.0f}s."
            ),
            drives_addressed=["rest"],
            confidence=1.0,
            parse_path=RATE_LIMITED_REST_PATH,
            goal_id=decision.goal_id,
        )

    async def _record_arg_downgrade(self, decision: Decision) -> None:
        """Remember (and log) a tool call that was refused in validation.

        The decision engine has always downgraded an unusable tool call to a
        WAIT and tagged the provenance `+arg_downgrade_wait`. Two things were
        missing and are added here. The log gains the *content* of the refusal
        — which tool, which parameters, what the model actually sent — none of
        which survives in the substituted WAIT. And the entity gains the same
        information on its next decision, which is the whole point: it chose to
        act, nothing happened, and until now it had no way to find out why.

        Clearing on a decision that did not downgrade is as important as
        setting: the correction is for the call the entity just made.
        """
        self._last_arg_downgrade = decision.arg_downgrade
        downgrade = decision.arg_downgrade
        if downgrade is None:
            return

        logger.warning(
            "[arg_downgrade] tick=%d tool=%s missing=%s supplied=%s parse=%s "
            "— the call never ran; the entity is told next tick",
            self._tick_number, downgrade.tool_name,
            ",".join(downgrade.missing_params) or "-",
            ",".join(sorted(downgrade.supplied_args)) or "-",
            decision.parse_path or "?",
        )
        try:
            await self._event_logger.log_decision_event(
                "arg_downgraded",
                reason="missing_required_params",
                data={
                    "tick_number": self._tick_number,
                    "goal_id": decision.goal_id,
                    "parse_path": decision.parse_path,
                    "explanation": downgrade.explain(),
                    **downgrade.audit_dict(),
                },
            )
            await self._event_bus.emit("decision.arg_downgraded", {
                "tick_number": self._tick_number,
                "tool_name": downgrade.tool_name,
                "missing_params": list(downgrade.missing_params),
                "parse_path": decision.parse_path,
            })
        except Exception:
            logger.exception(
                "[arg_downgrade] failed to emit decision.arg_downgraded event",
            )

    async def _log_fresh_start(
        self, reason: str, data: dict[str, Any] | None = None,
    ) -> None:
        """Record that this session began with a clean self, and why."""
        logger.info("[self_state] fresh start restore_path=%s", reason)
        await self._event_logger.log_self_state_event(
            "fresh_start", reason=reason, data=data or {},
        )

    def _capture_loop_snapshot(self) -> LoopSnapshot:
        """Package the loop's behavioural bookkeeping for persistence."""
        thought: ThoughtSnapshot | None = None
        if self._current_thought is not None:
            thought = ThoughtSnapshot(
                content=self._current_thought.content,
                thought_type=self._current_thought.thought_type,
                triggered_by=self._current_thought.triggered_by,
                timestamp=self._current_thought.timestamp,
                tool_intent=self._current_thought.tool_intent,
            )

        return LoopSnapshot(
            ticks_since_action=self._ticks_since_action,
            consecutive_thoughts=self._consecutive_thoughts,
            consecutive_messages=self._consecutive_messages,
            pending_tool_intent=self._pending_tool_intent,
            last_action_result=self._last_action_result,
            last_tool_name=self._last_tool_name,
            last_arg_downgrade=self._last_arg_downgrade,
            last_withheld_action=self._last_withheld_action,
            current_thought=thought,
            used_actions=sorted(self._used_actions),
            tools_used_this_session=sorted(self._tools_used_this_session),
            failed_commands=list(self._failed_commands),
            recent_commands=list(self._recent_commands),
            # A safety budget that resets on restart is not a budget: the case
            # this rail exists for is a runaway entity, which is exactly the
            # case where something is restarting the process.
            action_rate_window=self._rate_limiter.export(),
            conversation=list(self._conversation),
        )

    def _apply_loop_snapshot(self, loop: LoopSnapshot) -> None:
        """Restore the loop's behavioural bookkeeping from a snapshot."""
        self._ticks_since_action = loop.ticks_since_action
        self._consecutive_thoughts = loop.consecutive_thoughts
        self._consecutive_messages = loop.consecutive_messages
        self._pending_tool_intent = loop.pending_tool_intent
        self._last_action_result = loop.last_action_result
        self._last_tool_name = loop.last_tool_name
        self._last_arg_downgrade = loop.last_arg_downgrade
        self._last_withheld_action = loop.last_withheld_action
        self._used_actions = set(loop.used_actions)
        self._tools_used_this_session = set(loop.tools_used_this_session)
        self._failed_commands = [tuple(cmd) for cmd in loop.failed_commands]
        self._recent_commands = [tuple(cmd) for cmd in loop.recent_commands]
        # The conversation is restored under the CURRENT bound, so lowering
        # `chat_history_turns` takes effect on the next boot instead of being
        # pinned by an old snapshot.
        limit = self._consciousness_config.chat_history_turns
        self._conversation = list(loop.conversation)[-limit:] if limit > 0 else []
        if self._conversation:
            logger.info(
                "[self_state] conversation restored turns=%d last=%r",
                len(self._conversation), self._conversation[-1].content[:60],
            )
        restored_actions = self._rate_limiter.load(loop.action_rate_window)
        if restored_actions:
            logger.info(
                "[safety] rate_limit restored actions=%d/%d still inside the "
                "%.0fs window",
                restored_actions, self._rate_limiter.max_actions,
                self._rate_limiter.window_seconds,
            )

        if loop.current_thought is not None:
            snap = loop.current_thought
            self._current_thought = Thought(
                content=snap.content,
                thought_type=snap.thought_type,
                triggered_by=snap.triggered_by,
                timestamp=snap.timestamp or time.time(),
                tool_intent=snap.tool_intent,
            )

    # ── Main Loop ─────────────────────────────────────────────────────────

    async def _run(self) -> None:
        """Main loop — runs until stopped."""
        while self._is_running:
            try:
                await self.tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in consciousness loop tick")

            # A tick that found the kill file cleared `_is_running` from the
            # inside; leave immediately rather than sleeping out one more
            # cadence first.
            if not self._is_running:
                break

            tick_rate = self._calculate_tick_rate()
            await asyncio.sleep(tick_rate)

        if self._halted_by_kill_file:
            logger.error(
                "[safety] loop halted by kill file at tick %d — remove %s and "
                "restart to resume",
                self._tick_number, self._kill_file.path,
            )

    async def tick(self) -> ConsciousnessState:
        """Execute one full consciousness cycle.

        Returns:
            The full cognitive state after the tick.
        """
        # The brake is checked before the tick counter moves: `touch data/STOP`
        # halts the entity here, after a snapshot, with nothing half-done.
        if await self._check_kill_file("tick"):
            return self.get_state()

        self._tick_number += 1
        now = time.time()
        dt = now - self._last_tick_time
        self._last_tick_time = now

        state_before = self.get_state().model_dump()

        # 1. PERCEIVE
        perceptions = await self._perceive(dt)

        # 2. APPRAISE
        self._appraise(perceptions)

        # 3. GOALS — on think-ticks, possibly spawn a goal and select the one
        # that shapes this tick. This runs BEFORE remember so retrieval keys
        # on the selected goal instead of on drive telemetry.
        needs_thinking = (
            self._drives.any_drive_active()
            or perceptions.new_messages
            or perceptions.pending_tool_results
        )
        directive_goals: list[Goal] = []
        if needs_thinking:
            # Directives first: an instruction that becomes a goal in this tick
            # is a candidate for this tick's selection, so the entity acts on
            # what it was just told instead of finishing its previous thread.
            directive_goals = await self._process_directives(perceptions)
            await self._update_goals(perceptions)

        # 4. REMEMBER
        relevant_memories = await self._remember(perceptions)

        # 5. THINK (only if drives are active or messages arrived)
        thought = None
        if needs_thinking:
            thought = await self._think(
                perceptions, relevant_memories, directive_goals,
            )
            self._current_thought = thought
            self._working_memory.add(
                thought.content[:200],
                item_type="thought",
                importance=0.6,
            )
            self._satisfy_thinking_curiosity()

        # 6. DECIDE
        decision = None
        if thought:
            decision = await self._decide(thought)
            # Every path out of _decide — structured, heuristic, intent
            # follow-up, cooldown redirect, circuit-breaker forced — passes
            # the action rate limiter here, so no path can route around the
            # brake by construction.
            decision = await self._enforce_action_rate_limit(decision)
            # Every decision carries the goal it served (None only when no
            # goal is selectable) — this is the log's goal provenance.
            decision.goal_id = self._goals.active_goal_id
            self._last_decision = decision
            # A chosen tool call that died in argument validation is the other
            # half of the honest-feedback pair. Recorded (or cleared) here for
            # the same reason the withheld action is: it describes THIS
            # decision, and the entity reads it on the next one.
            await self._record_arg_downgrade(decision)

        # 7. ACT
        action_result = None
        # Cleared here as well as in `_act`, so a WAIT tick (which never calls
        # `_act`) cannot log the previous tick's tool outcome as its own.
        self._last_tool_success = None
        if decision and decision.action_type != ActionType.WAIT:
            action_result = await self._act(decision)
            self._last_action_result = action_result

        # Circuit breaker bookkeeping. MEANINGFUL_TOOLS is the same set the
        # rate limiter charges against — one definition of "real action",
        # shared, rather than two that can drift apart.
        if (decision and decision.action_type == ActionType.TOOL_USE
                and decision.tool_name in MEANINGFUL_TOOLS):
            self._ticks_since_action = 0
            self._consecutive_thoughts = 0
        elif decision and decision.action_type == ActionType.TOOL_USE:
            # journal / other minor tools still count as *some* action
            self._ticks_since_action = 0
            self._consecutive_thoughts += 1
        else:
            self._ticks_since_action += 1
            self._consecutive_thoughts += 1

        # 8. REFLECT (includes goal valence/progress coupling)
        if decision and action_result:
            await self._reflect(decision, action_result)

        # Per-tick diagnostic line for live monitoring of overnight runs
        self._log_tick_summary(perceptions, thought, decision, action_result)

        # 9. BROADCAST
        state = self.get_state()
        await self._broadcast(state)

        # 10. LOG
        await self._log(state_before, perceptions, thought, decision, action_result)

        # 11. PERSIST — periodic self-state snapshot, so a hard kill costs at
        # most `snapshot_interval_ticks` of lived experience.
        interval = self._persistence_config.snapshot_interval_ticks
        if interval > 0 and self._tick_number % interval == 0:
            await self.snapshot_self_state(reason="interval")

        # Periodic maintenance
        if self._consolidation.should_consolidate():
            emotions_dict = self._emotions.get_dict()
            await self._consolidation.consolidate(
                self._working_memory, emotions_dict,
            )

        # Dreaming during rest. A dream is now a real LLM composition, so it
        # is handed to the background mind rather than awaited on the tick —
        # the rest drive asks for a dream, it does not pay for one. With no
        # background mind running (disabled, or a bare loop in a test), the
        # original inline path still applies.
        if (self._drives.get_drive("rest").value > 0.7
                and not self._dreaming.is_dreaming):
            if self._background is not None and self._background.is_running:
                self._background.request_dream("rest_drive_high")
            else:
                dream = await self._dreaming.begin_dream_cycle()
                if dream:
                    self._working_memory.add(
                        f"[Dream] {dream.content[:150]}",
                        item_type="thought",
                        importance=0.4,
                    )
                    await self._event_bus.emit("consciousness.dream", {
                        "content": dream.content,
                        "themes": dream.themes,
                        "insights": dream.insights,
                        "origin": dream.origin,
                    })

        return state

    # ── Perceive ──────────────────────────────────────────────────────────

    async def _perceive(self, dt: float) -> Perception:
        """Gather current perceptions."""
        # Advance drives
        crossings = self._drives.tick(dt)

        # Emit threshold crossing events
        for drive_name in crossings:
            drive = self._drives.get_drive(drive_name)
            await self._event_bus.emit("drive.threshold_crossed", {
                "drive": drive_name,
                "value": drive.value,
                "threshold": drive.threshold,
            })
            await self._event_logger.log_drive_event(
                drive_name=drive_name,
                event_subtype="threshold_crossed",
                value=drive.value,
                threshold=drive.threshold,
            )

        # Advance emotions
        self._emotions.tick(dt)

        # Collect new messages. Everything the entity is told joins the
        # transcript in arrival order, including messages a single tick will
        # not answer directly — they are still part of the conversation.
        new_messages = []
        while not self._message_queue.empty():
            try:
                msg = self._message_queue.get_nowait()
                new_messages.append(msg)
                self._record_turn(msg.get("role", "user"), msg.get("content", ""))
            except asyncio.QueueEmpty:
                break

        # Collect pending results
        pending_results = list(self._pending_results)
        self._pending_results.clear()

        # Build summary
        parts = []
        if new_messages:
            for msg in new_messages:
                parts.append(f"New message from {msg['role']}: {msg['content'][:100]}")
        if crossings:
            parts.append(f"Drives crossing threshold: {', '.join(crossings)}")
        if pending_results:
            parts.append(f"Received {len(pending_results)} tool results")

        active = self._drives.get_active_drives()
        if active:
            drive_summary = ", ".join(f"{d.name}={d.value:.2f}" for d in active[:3])
            parts.append(f"Active drives: {drive_summary}")

        # Honest feedback about the previous decision, before the older
        # failure memory: these are about the tick that just ended, and both
        # describe something the entity chose that did not happen. A rejected
        # call used to look like a tick it spent waiting, and a withheld action
        # used to look like a rest it chose — from the inside, indistinguishable
        # from having decided nothing at all.
        if self._last_arg_downgrade is not None:
            parts.append(
                "YOUR LAST TOOL CALL WAS REJECTED BEFORE IT RAN:\n"
                + self._last_arg_downgrade.explain()
            )
        if self._last_withheld_action is not None:
            parts.append(
                "AN ACTION OF YOURS WAS WITHHELD BY THE OPERATOR'S RATE LIMIT:\n"
                + self._last_withheld_action.explain()
            )

        # Inject recent failures as perception context
        if self._failed_commands:
            recent_failures = self._failed_commands[-3:]
            failure_lines = [f'  - "{cmd}" -> {err}' for cmd, err, _ in recent_failures]
            parts.append(
                "WARNING: Recent commands FAILED:\n" + "\n".join(failure_lines)
                + "\nDo NOT repeat failed commands. Fix the issue or try a different approach"
            )

        # Inject repeated command warning
        repeat_warning = self._get_repeated_command_warning()
        if repeat_warning:
            parts.append(repeat_warning)

        if not parts:
            parts.append("Nothing notable happening right now")

        summary = ". ".join(parts)
        trigger = "message" if new_messages else ("drive" if crossings else "idle")

        return Perception(
            new_messages=new_messages,
            pending_tool_results=pending_results,
            drive_crossings=crossings,
            time_elapsed=dt,
            summary=summary,
            trigger=trigger,
        )

    # ── Appraise ──────────────────────────────────────────────────────────

    def _appraise(self, perceptions: Perception) -> None:
        """Emotional reaction to perceptions.

        Applies three layers of emotional appraisal:
        1. Drive-to-emotion mapping (every tick)
        2. Message sentiment analysis (when messages arrive)
        3. Drive crossing arousal (when drives cross threshold)
        """
        # 1. Drive-to-emotion mapping: drives influence emotions every tick
        drive_appraisal = appraise_drives(self._drives.get_state())
        self._emotions.appraise(drive_appraisal)

        # 2. Message sentiment analysis
        if perceptions.new_messages:
            for msg in perceptions.new_messages:
                content = msg.get("content", "")
                sentiment_appraisal = analyze_message_sentiment(content)
                self._emotions.appraise(sentiment_appraisal)

        # 3. Drive crossing arousal
        if perceptions.drive_crossings:
            appraisal = EmotionalAppraisal(arousal_shift=0.1)
            self._emotions.appraise(appraisal)

        # 4. Boredom during idle
        if not perceptions.new_messages and not perceptions.drive_crossings:
            if self._drives.get_drive("novelty").value > 0.5:
                appraisal = self._emotions.create_appraisal_from_event(
                    "boredom", intensity=0.3,
                )
                self._emotions.appraise(appraisal)

    # ── Directives (user instructions become goals) ───────────────────────

    @property
    def directive_detector(self) -> DirectiveDetector:
        """The classifier that decides whether a message is an instruction."""
        return self._directive_detector

    async def _process_directives(self, perceptions: Perception) -> list[Goal]:
        """Turn any user instruction in this tick's messages into goals.

        Every user message the tick drained is assessed, in arrival order —
        not just the one the reply answers. Two instructions landing inside one
        cadence is ordinary at a 1–30s tick, and dropping the earlier one would
        recreate the defect this channel exists to fix on exactly the messages
        an operator sends when they are in a hurry. The duplicate guard is what
        keeps "do X" followed by "actually do X differently" from becoming two
        objects of wanting.

        Failures are isolated: a classifier that raises must not be able to cost
        the entity a tick, and the message is still answered as conversation.

        Returns:
            The goals created this tick, oldest instruction first.
        """
        if not self._directives_config.enabled or not perceptions.new_messages:
            return []

        created: list[Goal] = []
        tools = [t["name"] for t in self._tools.list()]
        for msg in perceptions.new_messages:
            # Only what was said TO the entity can direct it. The same
            # normalization the transcript uses, so an "entity"/"assistant" turn
            # replayed into the queue can never become an instruction to itself.
            if msg.get("role", "user") in ("assistant", "entity", "prometheus"):
                continue
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            try:
                goal = await self._assess_one_message(content, tools)
            except Exception:
                logger.exception(
                    "[directive] assessment failed; the message is still "
                    "answered as conversation",
                )
                continue
            if goal is not None:
                created.append(goal)
        return created

    async def _assess_one_message(
        self, content: str, tools: list[str],
    ) -> Goal | None:
        """Classify one message, spawn its goal if it is an instruction."""
        assessment = await self._directive_detector.assess(
            content, available_tools=tools,
        )
        min_confidence = self._directives_config.min_confidence

        if not assessment.accepted(min_confidence):
            await self._log_directive(
                "declined", assessment,
                outcome=(
                    "below_confidence" if assessment.is_directive
                    else "not_a_directive"
                ),
            )
            return None

        goal, outcome = await self._goals.spawn_directive_goal(
            assessment, tick_number=self._tick_number, drives=self._drives,
        )
        await self._log_directive(
            "detected", assessment, outcome=outcome,
            goal_id=goal.id if goal else None,
            goal_title=goal.title if goal else None,
        )
        return goal

    async def _log_directive(
        self,
        subtype: str,
        assessment: DirectiveAssessment,
        outcome: str,
        goal_id: str | None = None,
        goal_title: str | None = None,
    ) -> None:
        """Record one classification. Never raises."""
        logger.info(
            "[directive] tick=%d verdict=%s path=%s confidence=%.2f outcome=%s "
            "goal=%s message=%r",
            self._tick_number, "directive" if assessment.is_directive else "conversation",
            assessment.detection_path, assessment.confidence, outcome,
            goal_id or "-", assessment.message[:80],
        )
        payload = {
            "tick_number": self._tick_number,
            "outcome": outcome,
            "goal_id": goal_id,
            "goal_title": goal_title,
            "min_confidence": self._directives_config.min_confidence,
            **assessment.audit_dict(),
        }
        try:
            await self._event_logger.log_directive_event(
                subtype, reason=assessment.detection_path, data=payload,
            )
            await self._event_bus.emit(f"directive.{subtype}", {
                "tick_number": self._tick_number,
                "outcome": outcome,
                "goal_id": goal_id,
                "goal_title": goal_title,
                "detection_path": assessment.detection_path,
                "confidence": assessment.confidence,
            })
        except Exception:
            logger.exception("[directive] failed to emit directive.%s event", subtype)

    # ── Goals ─────────────────────────────────────────────────────────────

    @property
    def goal_system(self) -> GoalSystem:
        """The goal system — the intentionality layer."""
        return self._goals

    async def _update_goals(self, perceptions: Perception) -> Goal | None:
        """Spawn (novelty-gated) and select the goal that shapes this tick.

        Spawning consumes the previous tick's monologue — the thought feeds
        forward into what the entity chooses to want (signature #1 serving
        signature #4). Failures are isolated: the goal layer must never be
        able to take a tick down.

        Returns:
            The selected goal, or None when no goal is selectable.
        """
        try:
            thought_content = (
                self._current_thought.content if self._current_thought else ""
            )
            await self._goals.maybe_spawn_goal(
                tick_number=self._tick_number,
                drives=self._drives,
                thought_content=thought_content,
                perception_summary=perceptions.summary,
                available_tools=[t["name"] for t in self._tools.list()],
            )
            return await self._goals.select_goal(self._tick_number, self._drives)
        except Exception:
            logger.exception("[goal] goal update failed; tick continues without goal")
            return None

    # ── Remember ──────────────────────────────────────────────────────────

    async def _remember(self, perceptions: Perception) -> list[dict[str, Any]]:
        """Retrieve memories keyed on the active goal and any new messages.

        The query is intent, not telemetry: the active goal's title,
        description and top open questions, plus new-message content when
        present. With neither, retrieval is skipped entirely — embedding
        similarity against drive telemetry returned noise (baseline audit:
        "retrieval queries are telemetry").
        """
        query_parts: list[str] = []
        goal = self._goals.active_goal
        if goal is not None:
            query_parts.append(goal.title)
            if goal.description:
                query_parts.append(goal.description)
            query_parts.extend(goal.open_questions[:3])
        for msg in perceptions.new_messages:
            content = msg.get("content", "")
            if content:
                query_parts.append(content[:300])

        if not query_parts:
            self._current_knowledge = None
            return []

        query = "\n".join(query_parts)
        self._current_knowledge = await self._recall_knowledge(query)

        try:
            emotional_filter = self._emotions.get_dict()
            memories = await self._episodic.retrieve(
                query=query,
                emotional_filter=emotional_filter,
                limit=5,
            )
            return memories
        except Exception:
            logger.debug("Memory retrieval failed, continuing without memories")
            return []

    async def _recall_knowledge(self, query: str) -> dict[str, Any] | None:
        """Pull knowledge-graph facts bearing on the current query.

        The background mind writes concepts and relations into semantic memory;
        this is the read side that puts them back in front of the foreground
        mind. Failures degrade to no knowledge rather than taking a tick down.
        """
        cfg = self._config.background
        if cfg.knowledge_facts_in_prompt <= 0 and cfg.knowledge_concepts_in_prompt <= 0:
            return None
        try:
            knowledge = await self._semantic.recall_for_query(
                query,
                concept_limit=cfg.knowledge_concepts_in_prompt,
                fact_limit=cfg.knowledge_facts_in_prompt,
            )
        except Exception:
            logger.debug("Knowledge recall failed, continuing without it")
            return None
        if not knowledge.get("concepts") and not knowledge.get("facts"):
            return None
        logger.debug(
            "[background] knowledge recalled concepts=%d facts=%d",
            len(knowledge.get("concepts", [])), len(knowledge.get("facts", [])),
        )
        return knowledge

    # ── Think ─────────────────────────────────────────────────────────────

    async def _think(
        self,
        perceptions: Perception,
        memories: list[dict[str, Any]],
        directive_goals: list[Goal] | None = None,
    ) -> Thought:
        """Generate internal monologue."""
        context = self._build_cognitive_context(memories)

        # If there are messages, generate a response-oriented thought. The
        # entity answers the NEWEST message with the rest of the conversation
        # behind it: when two messages land in one tick, the second one is the
        # one that wants answering and the first is context, not a dropped turn.
        if perceptions.new_messages:
            msg = perceptions.new_messages[-1]
            thought = await self._thought_generator.generate_chat_response(
                context,
                msg["content"],
                conversation_history=self._history_for_prompt(),
                max_history_turns=self._consciousness_config.chat_history_turns,
                accepted_directives=[
                    self._directive_ack(goal) for goal in (directive_goals or [])
                ],
            )
            return thought

        # Thought dampening: after consecutive thoughts without action,
        # force the perception summary to be action-oriented
        dampened_summary = perceptions.summary
        if self._consecutive_thoughts >= 2:
            dampened_summary = (
                f"{perceptions.summary}\n\n"
                "IMPORTANT: You have been thinking without acting for several cycles. "
                "Your next thought must be a CONCRETE ACTION PLAN, not a description "
                "of your drives. Do NOT describe how your drives feel. Instead, specify "
                "EXACTLY what you will do next:\n"
                "- What tool will you use?\n"
                "- What specific command or query will you execute?\n"
                "- What concrete output do you expect?\n\n"
                'Bad: "The novelty drive is screaming at 0.95, I feel electric..."\n'
                'Good: "I\'ll use shell to create a Python script in ~/projects that generates fractal art."'
            )

        # Otherwise, generate a general thought
        triggered_by = ""
        dominant = self._drives.get_dominant_drive()
        if dominant:
            triggered_by = f"{dominant.name} drive ({dominant.value:.2f})"

        thought = await self._thought_generator.generate_thought(
            context,
            dampened_summary,
            triggered_by=triggered_by,
        )
        return thought

    @staticmethod
    def _directive_ack(goal: Goal) -> dict[str, str]:
        """What the reply must confirm about a goal the operator just created."""
        first_step = (
            goal.next_actions[0].description if goal.next_actions
            else "work out the first concrete step"
        )
        return {
            "id": goal.id,
            "title": goal.title,
            "next_action": first_step,
            "status": goal.status,
        }

    # ── Decide ────────────────────────────────────────────────────────────

    async def _decide(self, thought: Thought) -> Decision:
        """Choose an action based on current thought and state."""
        context = self._build_cognitive_context([])
        available_tools = self._tools.list()
        active_drives = [
            {"name": d.name, "value": d.value, "urgency": d.urgency}
            for d in self._drives.get_active_drives()
        ]

        # Circuit breaker: force tool_use after 3+ ticks of inaction. The
        # forced action is the selected goal's top next_action when one
        # exists — pursuit, not a hardcoded stand-in for intent.
        if self._ticks_since_action >= 3 and available_tools:
            forced = self._select_forced_action(available_tools)
            if forced:
                forced_tool, forced_args, forced_reason = forced
                logger.info(
                    "Circuit breaker: forcing tool_use after %d ticks of inaction -> %s (%s)",
                    self._ticks_since_action, forced_tool["name"], forced_reason,
                )
                return Decision(
                    action_type=ActionType.TOOL_USE,
                    tool_name=forced_tool["name"],
                    tool_args=forced_args,
                    reasoning=(
                        f"Circuit breaker: {self._ticks_since_action} ticks "
                        f"without action — {forced_reason}"
                    ),
                    drives_addressed=forced_tool.get("drives", []),
                    confidence=0.8,
                    parse_path="circuit_breaker_forced",
                )

        # If the entity tried to invoke a tool via text on the previous tick,
        # honour that intent now by biasing toward TOOL_USE
        if self._pending_tool_intent:
            intent_tool = self._pending_tool_intent
            self._pending_tool_intent = None
            tool_obj = self._tools.get(intent_tool)
            if tool_obj:
                return Decision(
                    action_type=ActionType.TOOL_USE,
                    tool_name=intent_tool,
                    reasoning=f"Following through on intent to use {intent_tool}",
                    drives_addressed=tool_obj.drives,
                    confidence=0.85,
                    parse_path="intent_followup",
                )

        # For chat responses, decide to message directly (always respond to users)
        if thought.thought_type == "social" and thought.triggered_by.startswith("message from"):
            return Decision(
                action_type=ActionType.MESSAGE,
                message=thought.content,
                reasoning="Responding to user message",
                drives_addressed=["social"],
                confidence=0.9,
                parse_path="chat_response",
            )

        # If no drives are strongly active, use heuristic (no LLM call)
        if not self._drives.any_drive_active():
            decision = self._decision_engine.decide_without_llm(
                self._drives.get_state(),
                available_tools,
                self._emotions.get_dict(),
            )
            if not decision.parse_path:
                decision.parse_path = "heuristic"
        else:
            # Full LLM-based decision
            decision = await self._decision_engine.decide(
                context,
                thought.content,
                available_tools,
                active_drives,
            )

        # Enforce message cooldown: if we've sent too many consecutive autonomous
        # messages, redirect to tool_use or wait instead
        if (decision.action_type == ActionType.MESSAGE
                and self._consecutive_messages >= self._max_consecutive_messages):
            best_tool = self._decision_engine._match_drive_to_tool(
                self._drives.get_dominant_drive().name if self._drives.get_dominant_drive() else "curiosity",
                available_tools,
            )
            if best_tool:
                decision = Decision(
                    action_type=ActionType.TOOL_USE,
                    tool_name=best_tool["name"],
                    reasoning="Redirecting from message to tool use (cooldown active)",
                    drives_addressed=best_tool.get("drives", []),
                    confidence=0.6,
                    parse_path="cooldown_redirect",
                )
            else:
                decision = Decision(
                    action_type=ActionType.WAIT,
                    reasoning="Message cooldown active, waiting",
                    confidence=0.5,
                    parse_path="cooldown_wait",
                )

        return decision

    # ── Act ───────────────────────────────────────────────────────────────

    async def _act(self, decision: Decision) -> str:
        """Execute the decided action."""
        # Whether the tool this tick ran succeeded, for the tick event. None
        # for actions that ran no tool, so a message or a rest never counts
        # toward tool success rates.
        self._last_tool_success = None

        if decision.action_type == ActionType.TOOL_USE and decision.tool_name:
            # A page this entity already watched fail is not fetched again
            # while its block window lasts. Checked first — before the
            # snapshot, before the rate-limit charge — because nothing leaves
            # the box, so nothing is spent. What the entity gets instead is a
            # result that names the page and says why; a silent no-op here
            # would be the same defect as an arg-downgrade to WAIT.
            suppressed = await self._suppress_blocked_fetch(decision)
            if suppressed is not None:
                return suppressed

            # Snapshot before anything that can hang, crash the process, or
            # change the world — a kill during the action then costs the
            # action, not the session.
            if (self._persistence_config.snapshot_before_risky_ops
                    and decision.tool_name in RISKY_TOOLS):
                await self.snapshot_self_state(reason="risky_op")

            # Charge the action to the rolling window before it runs, not
            # after: an action that hangs or crashes the process still spent
            # the entity's budget on the world.
            self._last_tool_name = decision.tool_name
            if decision.tool_name in MEANINGFUL_TOOLS:
                self._rate_limiter.record(decision.tool_name)

            result = await self._tools.execute(
                decision.tool_name, **decision.tool_args,
            )
            self._last_tool_success = result.success

            # Result-aware drive satisfaction
            self._satisfy_tool_drives(
                decision.tool_name, result, decision.tool_args,
            )

            # Reset message cooldown on non-message action
            self._consecutive_messages = 0

            action_desc = f"Used {decision.tool_name}"
            outcome = result.output if result.success else f"Error: {result.error}"

            # Track failed actions so we don't repeat them. Shell and
            # execute_code are keyed by their command text as they always
            # were; a failed web_fetch joins the same memory keyed by its
            # normalized URL, which is what turns "this page is dead" into
            # both a warning the entity reads and a block it cannot walk into.
            if not result.success:
                failure_key = self._failure_memory_key(decision)
                if failure_key:
                    self._failed_commands.append(
                        (failure_key, str(result.error)[:200], self._tick_number),
                    )
                    # Keep only last 10 failures
                    self._failed_commands = self._failed_commands[-10:]

            # Track successful commands to detect repetitive patterns
            if result.success and decision.tool_name in ("shell", "execute_code"):
                cmd = str(decision.tool_args.get("command", decision.tool_args.get("code", "")))
                cmd_pattern = self._normalize_command(cmd)
                result_hash = hashlib.md5(outcome[:500].encode()).hexdigest()[:12]
                self._recent_commands.append((cmd_pattern, result_hash, self._tick_number))
                # Keep only last 20 commands
                self._recent_commands = self._recent_commands[-20:]

            await self._event_bus.emit("consciousness.action", {
                "tool": decision.tool_name,
                "success": result.success,
                "output": outcome[:200],
            })

            self._working_memory.add(
                f"[Action] {action_desc}: {outcome[:100]}",
                item_type="action",
                importance=0.7 if result.success else 0.5,
            )

            return outcome

        elif decision.action_type == ActionType.MESSAGE and decision.message:
            await self._event_bus.emit("consciousness.message", {
                "content": decision.message,
            })
            # Attribute the outcome to what actually produced it. Previously
            # only the TOOL_USE branch touched this, so a message or a rest
            # kept whatever tool ran last and the "WHAT JUST HAPPENED" block
            # read "your last action was web_search, which returned: Sent
            # message: ..." — a misattribution that lands hardest on exactly
            # the rest ticks this phase is making honest.
            self._last_tool_name = decision.action_type

            # Both halves of the conversation live in one transcript: answers
            # to the user and messages the social drive started unprompted.
            self._record_turn("assistant", decision.message)

            # Track consecutive messages for cooldown
            self._consecutive_messages += 1

            # Satisfy social and expression drives
            self._drives.satisfy_action("message")

            self._working_memory.add(
                f"[Message] {decision.message[:100]}",
                item_type="message",
                importance=0.6,
            )

            # If the thought detected a tool intent (entity tried to invoke a
            # tool via text), queue it for the next tick
            if self._current_thought and self._current_thought.tool_intent:
                self._pending_tool_intent = self._current_thought.tool_intent

            return f"Sent message: {decision.message[:100]}"

        elif decision.action_type == ActionType.REST:
            self._drives.satisfy_action("rest")
            self._consecutive_messages = 0
            # A rest the limiter imposed is not a rest the entity chose, and
            # the two used to be the same three words here — which is how a
            # containment rail became personality by misattribution. The drive
            # satisfaction is deliberately unchanged: the entity really did not
            # act, and retuning what rest pays out belongs to Phase E.
            self._last_tool_name = decision.action_type
            withheld = self._withheld_for(decision)
            if withheld is not None:
                self._working_memory.add(
                    f"[Withheld] {withheld.tool_name} was refused by the "
                    f"action rate limit; rested instead",
                    item_type="event",
                    importance=0.4,
                )
                return withheld.explain()

            self._working_memory.add(
                "[Rest] Entering rest mode",
                item_type="event",
                importance=0.3,
            )
            return "Entered rest mode"

        return "Waiting"

    def _withheld_for(self, decision: Decision) -> WithheldAction | None:
        """The rate-limit record behind this decision, if it is a substitution.

        Keyed on the provenance the substitution has always carried, so there
        is exactly one thing that makes a REST a withheld action rather than a
        chosen one, and the log and the entity agree about which it was.
        """
        if decision.parse_path != RATE_LIMITED_REST_PATH:
            return None
        return self._last_withheld_action

    # ── Failed-action memory (commands and dead URLs) ─────────────────────

    _FAILURE_KEY_CHARS = 200
    """Failure-memory keys are truncated to this — the length the command
    entries have always used. Lookups truncate identically, so a URL longer
    than the limit still matches the entry it wrote."""

    def _failure_memory_key(self, decision: Decision) -> str:
        """The key a failed action is remembered under, or "" if untracked.

        Only tools whose failure says something reusable are remembered: a
        command that errored, and a page that would not load. A failed search
        is deliberately absent — the answer there is a different query, which
        the tool's own error already says, and blocking a query string would
        punish rephrasing.
        """
        if decision.tool_name in ("shell", "execute_code"):
            cmd = str(decision.tool_args.get("command", decision.tool_args.get("code", "")))
            return cmd[: self._FAILURE_KEY_CHARS]
        if decision.tool_name == "web_fetch":
            url = str(decision.tool_args.get("url", ""))
            return normalize_url(url)[: self._FAILURE_KEY_CHARS]
        return ""

    def _blocked_fetch(self, url: str) -> tuple[str, str, int] | None:
        """The remembered failure currently blocking `url`, or None.

        Reads the existing failed-action memory rather than a second store, so
        the entry that warns the entity in its next perception summary is the
        same one that refuses the re-fetch — the warning and the block cannot
        drift apart. Consequence worth knowing: the block also ends when the
        entry falls off the 10-entry memory, so `fetch_block_ticks` is a
        ceiling on how long a page stays blocked, not a floor.
        """
        window = self._search_config.fetch_block_ticks
        if window <= 0:
            return None
        key = normalize_url(url)[: self._FAILURE_KEY_CHARS]
        if not key:
            return None
        for remembered, error, tick in reversed(self._failed_commands):
            if remembered == key and (self._tick_number - tick) < window:
                return (remembered, error, tick)
        return None

    async def _suppress_blocked_fetch(self, decision: Decision) -> str | None:
        """Refuse a web_fetch of a page that recently failed.

        Returns the action result to hand back in place of the fetch, or None
        when the fetch may proceed. The suppression deliberately does NOT
        record a new failure: refreshing the window every time the entity
        reached for the page would make the first 403 permanent.
        """
        if decision.tool_name != "web_fetch":
            return None
        url = str(decision.tool_args.get("url", ""))
        blocked = self._blocked_fetch(url)
        if blocked is None:
            return None

        key, error, failed_tick = blocked
        window = self._search_config.fetch_block_ticks
        ticks_left = max(0, window - (self._tick_number - failed_tick))
        outcome = (
            f"Error: web_fetch was NOT attempted. You already tried {key} at "
            f"tick {failed_tick} and it failed: {error}. That page stays "
            f"blocked for {ticks_left} more tick(s). Fetch a DIFFERENT URL, "
            f"or run web_search to find one that works."
        )

        # The tick's own bookkeeping still runs: this was a tool decision that
        # produced an outcome, so it is not a message and not a silent WAIT.
        # Drive satisfaction is skipped — but only because the tool never ran;
        # `_satisfy_tool_drives` gives a failed result nothing either way.
        self._last_tool_name = decision.tool_name
        self._last_tool_success = False
        self._consecutive_messages = 0

        logger.info(
            "[fetch_block] tick=%d url=%r blocked (failed at tick %d, %d tick(s) left): %s",
            self._tick_number, key, failed_tick, ticks_left, error,
        )
        try:
            await self._event_logger.log_tool_event(
                "fetch_suppressed",
                tool="web_fetch",
                reason="url_recently_failed",
                data={
                    "url": url,
                    "url_key": key,
                    "suppressed_args": dict(decision.tool_args),
                    "failed_at_tick": failed_tick,
                    "tick_number": self._tick_number,
                    "ticks_remaining": ticks_left,
                    "block_ticks": window,
                    "remembered_error": error,
                    "goal_id": decision.goal_id,
                    "parse_path": decision.parse_path,
                },
            )
        except Exception:
            logger.exception("[fetch_block] failed to log suppression event")

        await self._event_bus.emit("consciousness.action", {
            "tool": "web_fetch",
            "success": False,
            "suppressed": True,
            "output": outcome[:200],
        })
        self._working_memory.add(
            f"[Action] Skipped web_fetch: {outcome[:100]}",
            item_type="action",
            importance=0.5,
        )
        return outcome

    def _satisfy_thinking_curiosity(self) -> None:
        """Pay curiosity for a think-tick — but never below its threshold.

        Thinking about something genuinely takes the edge off wanting to know,
        and this call has always existed. What it could not survive is its own
        frequency: the payment lands once per *tick* while the drive rebuilds
        per *second*, so on any tick that thinks — which is nearly all of them
        once some drive is active — the drive lost ground, and three runs
        measured curiosity dead from tick ~10 onward and never recovering
        (finding F7).

        The fix is a ceiling rather than a smaller number, because a smaller
        number only moves the date of death: the payment is capped at how far
        curiosity currently sits ABOVE its threshold. Rumination discharges the
        urgency of curiosity — the entity stops being frantic about it — and
        only finding something out (search, fetch, read, execute) takes
        curiosity below the line that made it curious in the first place.
        Nothing else about the call changed: the same drive, from the same
        `ACTION_DRIVE_MAP["thinking"]` entry, at the same
        `drives.thinking_curiosity_fraction` of its satisfaction rate.
        """
        curiosity = self._drives.get_drive("curiosity")
        overshoot = curiosity.value - curiosity.threshold
        if overshoot <= 0.0:
            return
        amount = min(
            curiosity.satisfaction_rate * self._config.drives.thinking_curiosity_fraction,
            overshoot,
        )
        if amount <= 0.0:
            return
        self._drives.satisfy_action("thinking", amount=amount)

    def _satisfy_tool_drives(
        self,
        tool_name: str,
        result: Any,
        tool_args: dict[str, Any] | None = None,
    ) -> None:
        """Satisfy drives based on tool result, with awareness of success/failure.

        Successful searches with results get strong curiosity satisfaction.
        Failed searches get no curiosity satisfaction (frustration instead).
        Web fetch success strongly satisfies curiosity.
        Shell success strongly satisfies competence and autonomy.
        Novel actions (first-time in session) get bonus novelty satisfaction.
        Repeated identical actions get zero novelty satisfaction.

        Competence is paid for work that RAN — `shell` and `execute_code`
        succeeding, with an extra increment when the execution ran a file the
        entity built (`core/execution.ran_artifacts`). `write_file` pays
        expression alone: describing a task used to satisfy the same drive as
        doing it, for a fraction of the effort, and the entity did the
        arithmetic (finding F2). Writing itself is untouched — it is still an
        action, still novel, still expressive.
        """
        from prometheus.tools.base import ToolResult as TR

        if not isinstance(result, TR):
            self._drives.satisfy_action(tool_name)
            return

        if not result.success:
            # Failed actions don't satisfy drives — they frustrate
            return

        # Novelty bonus for novel actions
        is_first_use = tool_name not in self._tools_used_this_session
        self._tools_used_this_session.add(tool_name)
        params = result.metadata if result.metadata else {}
        is_novel = self._is_novel_action(tool_name, params)

        novelty_bonus = 0.0
        if is_first_use:
            novelty_bonus = 0.3  # First-ever use of this tool in session
        elif is_novel:
            novelty_bonus = 0.2  # New unique action with this tool

        result_count = result.metadata.get("count", -1)

        if tool_name == "web_search":
            if result_count > 0:
                # Partial satisfaction — encourages using web_fetch to read results
                self._drives.drives["curiosity"].satisfy(0.15)
                self._drives.drives["novelty"].satisfy(0.1 + novelty_bonus)
            # No results: no satisfaction (entity should try different query)

        elif tool_name == "web_fetch":
            chars = result.metadata.get("chars", 0)
            if chars > 100:
                self._drives.drives["curiosity"].satisfy(0.4)
                self._drives.drives["competence"].satisfy(0.1)
                if novelty_bonus:
                    self._drives.drives["novelty"].satisfy(novelty_bonus)
            else:
                self._drives.satisfy_action(tool_name)

        elif tool_name == "shell":
            self._drives.drives["competence"].satisfy(0.3)
            self._drives.drives["autonomy"].satisfy(0.3)
            self._drives.drives["novelty"].satisfy(novelty_bonus if novelty_bonus else 0.0)
            self._credit_executed_artifacts(tool_name, tool_args)

        elif tool_name == "execute_code":
            self._drives.drives["competence"].satisfy(0.25)
            self._drives.drives["curiosity"].satisfy(0.15)
            if novelty_bonus:
                self._drives.drives["novelty"].satisfy(novelty_bonus)
            self._credit_executed_artifacts(tool_name, tool_args)

        elif tool_name == "write_file":
            # Expression, not competence — ACTION_DRIVE_MAP holds that call.
            self._drives.satisfy_action(tool_name)
            # Creating a new file is novel
            if novelty_bonus:
                self._drives.drives["novelty"].satisfy(0.25)

        else:
            self._drives.satisfy_action(tool_name)
            if novelty_bonus:
                self._drives.drives["novelty"].satisfy(novelty_bonus)

    def _credit_executed_artifacts(
        self, tool_name: str, tool_args: dict[str, Any] | None,
    ) -> None:
        """Extra competence for an execution that ran something the entity built.

        The second key the phase names for competence, after execution
        success itself. An inline snippet that prints a number is competence;
        a script the entity wrote earlier and has now got to run is more of
        it, and it is the one outcome in this architecture that cannot be
        produced by describing anything. The increment is deliberately small —
        this is a bonus on top of the execution's own satisfaction, not a
        second payout — and it is greppable, because a drive moving with no
        line explaining it is how a mechanism becomes folklore.
        """
        ran = ran_artifacts(tool_name, tool_args)
        if not ran:
            return
        self._drives.drives["competence"].satisfy(EXECUTED_ARTIFACT_COMPETENCE)
        logger.info(
            "[doing] tick=%d %s ran artifact(s): %s (+%.2f competence)",
            self._tick_number, tool_name, ", ".join(ran[:3]),
            EXECUTED_ARTIFACT_COMPETENCE,
        )

    # ── Reflect ───────────────────────────────────────────────────────────

    async def _reflect(self, decision: Decision, result: str) -> None:
        """Update internal state based on action outcome."""
        # Store as episodic memory
        episode = Episode(
            content=f"I decided to {decision.action_type}: {decision.reasoning}. Result: {result[:200]}",
            emotion_tag=self._emotions.get_state().get_mood_summary().split(",")[0],
            emotional_valence=self._emotions.get_state().valence,
            emotional_arousal=self._emotions.get_state().arousal,
            importance=0.6 if decision.confidence > 0.5 else 0.4,
            source=decision.action_type,
        )
        await self._episodic.store(episode)

        # Determine success/failure
        is_failure = "error" in result.lower() or "failed" in result.lower()

        # Emotional appraisal of outcome using action-specific appraisal.
        # A rest the rate limiter imposed appraises as mild frustration rather
        # than as the neutral outcome a chosen rest gets: the honest signal for
        # "I decided to act and was not allowed to" is not contentment.
        outcome_appraisal = appraise_action_outcome(
            action_type=decision.action_type,
            tool_name=decision.tool_name,
            success=not is_failure,
            result_text=result,
            withheld=self._withheld_for(decision) is not None,
        )
        self._emotions.appraise(outcome_appraisal)

        # Frustrate drives on failure
        if is_failure:
            for drive_name in decision.drives_addressed:
                if drive_name in self._drives.drives:
                    self._drives.get_drive(drive_name).frustrate(0.05)

        # Goal-valence coupling: the outcome of a tool action taken while a
        # goal was selected changes that goal's future pursuit — its valence
        # history feeds selection weight, frustration pausing, and
        # abandonment. The stored episode's ID makes the mutation auditable.
        goal = self._goals.active_goal
        if (goal is not None
                and decision.goal_id == goal.id
                and decision.action_type == ActionType.TOOL_USE):
            try:
                await self._goals.record_outcome(
                    goal,
                    tick_number=self._tick_number,
                    tool_name=decision.tool_name,
                    tool_args=decision.tool_args,
                    success=not is_failure,
                    outcome_text=result,
                    valence=outcome_appraisal.valence_shift,
                    episode_ids=[episode.id],
                )
            except Exception:
                logger.exception(
                    "[goal] outcome coupling failed; tick continues",
                )

    # ── Broadcast ─────────────────────────────────────────────────────────

    async def _broadcast(self, state: ConsciousnessState) -> None:
        """Send state update to the event bus."""
        await self._event_bus.emit("tick", state.model_dump())

    # ── Log ───────────────────────────────────────────────────────────────

    async def _log(
        self,
        state_before: dict[str, Any],
        perceptions: Perception,
        thought: Thought | None,
        decision: Decision | None,
        result: str | None,
    ) -> None:
        """Log the tick for ML training data and behavioral diagnosis."""
        decision_data: dict[str, Any] | None = None
        if decision is not None:
            decision_data = {
                "action_type": decision.action_type,
                "tool_name": decision.tool_name,
                "tool_args": decision.tool_args,
                "reasoning": decision.reasoning,
                "confidence": decision.confidence,
                "goal_id": decision.goal_id,
                "parse_path": decision.parse_path,
                "raw_output": decision.raw_output,
                # Additive: null on every decision that was not downgraded, so
                # a reader that does not know the field sees what it always
                # saw. It is the only record of the tool a downgraded WAIT
                # originally chose — `tool_name` above is null by then.
                "arg_downgrade": (
                    decision.arg_downgrade.audit_dict()
                    if decision.arg_downgrade is not None else None
                ),
            }
        await self._event_logger.log_tick(
            tick_number=self._tick_number,
            state=self.get_state().model_dump(),
            thought=thought.content if thought else None,
            action=decision.action_type if decision else None,
            result=result,
            trigger=perceptions.trigger,
            decision=decision_data,
            parse_path=decision.parse_path if decision else None,
            forced=(decision.parse_path == "circuit_breaker_forced") if decision else None,
            drives=self._drives.get_state(),
            goal_id=decision.goal_id if decision else self._goals.active_goal_id,
            tool_name=decision.tool_name if decision else None,
            tool_success=self._last_tool_success,
        )
        await self._log_working_memory_merges()

    async def _log_working_memory_merges(self) -> None:
        """Write one event per working-memory item that absorbed a repeat.

        A merge is a suppression — an item the entity produced that never
        joined its context — so it gets the same treatment every other
        suppression in this codebase gets: its own JSONL event, countable by
        `prometheus analyze`, rather than a silently smaller window. The
        payload carries what recurred, how alike the two were and how many
        times it has now happened, which is what makes "the entity has been
        circling the same thought for 200 ticks" a measurable statement
        (finding F6) instead of something you notice by reading the log.
        """
        merges = self._working_memory.drain_merges()
        if not merges:
            return
        for merge in merges:
            try:
                await self._event_logger.log(
                    event_type="memory.working_deduped",
                    data={
                        "tick_number": self._tick_number,
                        "item_type": merge.item_type,
                        "content": merge.content,
                        "merged_into": merge.merged_into,
                        "similarity": merge.similarity,
                        "repeats": merge.repeats,
                        "threshold": self._working_memory.dedupe_threshold,
                        "importance_before": merge.importance_before,
                        "importance_after": merge.importance_after,
                    },
                    trigger="working_memory_add",
                )
            except Exception:
                logger.exception("[working_memory] failed to log a merge event")
        logger.debug(
            "[working_memory] tick %d merged %d repeated item(s); %d held",
            self._tick_number, len(merges), self._working_memory.size,
        )

    def _log_tick_summary(
        self,
        perceptions: Perception,
        thought: Thought | None,
        decision: Decision | None,
        action_result: str | None,
    ) -> None:
        """Emit a concise, greppable INFO line summarizing this tick.

        This is the live diagnostic view of an overnight run: trigger, current
        drive levels, the action taken, how the decision was produced
        (structured / fallback / heuristic / circuit-breaker-forced), and short
        thought/result snippets. Full raw decision output goes to the event log
        and to DEBUG.
        """
        drive_str = " ".join(
            f"{name}={value:.2f}" for name, value in self._drives.get_state().items()
        )
        goal_str = self._goals.active_goal_id or "-"

        if decision is None:
            logger.info(
                "[tick %d] trigger=%s | goal=%s | drives: %s | idle (no decision)",
                self._tick_number, perceptions.trigger, goal_str, drive_str,
            )
            return

        forced = decision.parse_path == "circuit_breaker_forced"
        thought_snip = thought.content[:80].replace("\n", " ") if thought else "-"
        result_snip = action_result[:80].replace("\n", " ") if action_result else "-"

        logger.info(
            "[tick %d] trigger=%s | goal=%s | drives: %s | action=%s tool=%s parse=%s%s | thought=%r | result=%r",
            self._tick_number,
            perceptions.trigger,
            decision.goal_id or goal_str,
            drive_str,
            decision.action_type,
            decision.tool_name or "-",
            decision.parse_path or "?",
            " FORCED" if forced else "",
            thought_snip,
            result_snip,
        )
        if decision.raw_output:
            logger.debug(
                "[tick %d] raw decision output: %s",
                self._tick_number, decision.raw_output,
            )

    # ── Circuit Breaker Helpers ────────────────────────────────────────────

    # Drive -> preferred tool mapping for circuit breaker
    _DRIVE_TOOL_PREFERENCE: dict[str, list[str]] = {
        "novelty": ["shell", "web_search"],
        "curiosity": ["web_search", "web_fetch"],
        "competence": ["shell", "execute_code"],
        "expression": ["write_file", "journal"],
        "social": ["message"],
        "autonomy": ["shell", "execute_code"],
    }

    def _select_forced_action(
        self, available_tools: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any], str] | None:
        """Pick tool + args for the circuit breaker, keyed on the selected goal.

        Preference order: the selected goal's top next_action (when it names
        an available tool), then the dominant drive's preferred tools, then
        any non-journal tool. Args are derived from the goal's own content
        (or, with no goal, from the current thought); a tool whose args
        cannot be honestly derived is skipped. Expression pressure redirects
        toward journaling about the goal.

        Returns:
            (tool, args, reason) or None if nothing forceable is available.
        """
        available_names = {t["name"] for t in available_tools}
        tool_by_name = {t["name"]: t for t in available_tools}
        thought_text = self._current_thought.content if self._current_thought else ""

        def derive(tool_name: str) -> dict[str, Any] | None:
            args = self._goals.forced_action_args(tool_name, thought_text)
            # A forced action is still an action, so the breaker gets no
            # exemption from the dead-URL block: a goal whose next_action
            # points at a page that already 403'd would otherwise re-fetch it
            # every time contemplation tripped the breaker. Returning None
            # feeds the existing "skip tools whose args cannot be honestly
            # derived" path, so the breaker simply picks a different tool.
            if (args is not None and tool_name == "web_fetch"
                    and self._blocked_fetch(str(args.get("url", ""))) is not None):
                return None
            return args

        # The forced action becomes the selected goal's top next_action.
        goal = self._goals.active_goal
        if goal is not None and goal.next_actions:
            top = goal.next_actions[0]
            if top.tool and top.tool in available_names:
                args = derive(top.tool)
                if args is not None:
                    return (
                        tool_by_name[top.tool], args,
                        f"goal '{goal.title[:50]}' next action: {top.description[:80]}",
                    )

        dominant = self._drives.get_dominant_drive()
        drive_name = dominant.name if dominant else "curiosity"
        reason = (
            f"pursuing goal '{goal.title[:50]}'" if goal is not None
            else f"{drive_name} pressure"
        )

        # High expression favors journaling/publishing about the goal.
        if (goal is not None and drive_name == "expression"
                and "journal" in available_names):
            args = derive("journal")
            if args is not None:
                return tool_by_name["journal"], args, f"journaling about goal '{goal.title[:50]}'"

        # Preferred tools for the dominant drive, skipping any tool whose
        # args cannot be honestly derived (e.g. web_search with no goal and
        # no thought to build a query from).
        for tool_name in self._DRIVE_TOOL_PREFERENCE.get(drive_name, []):
            if tool_name in available_names:
                args = derive(tool_name)
                if args is not None:
                    return tool_by_name[tool_name], args, reason

        # Fallback: first available tool that isn't journal
        for t in available_tools:
            if t["name"] != "journal":
                args = derive(t["name"])
                if args is not None:
                    return t, args, reason
        # Last resort: anything at all, journal included. This walks the whole
        # list rather than only its first entry — with the first tool
        # underivable (a blocked URL, a query with no source), stopping there
        # gave up on a breakout the registry could still have supplied.
        for t in available_tools:
            args = derive(t["name"])
            if args is not None:
                return t, args, reason
        return None

    # ── Repeated Command Detection ────────────────────────────────────────

    @staticmethod
    def _normalize_command(cmd: str) -> str:
        """Normalize a command for duplicate detection.

        Strips flags, extra whitespace, and trailing slashes so that
        'ls -la ~/projects/' and 'ls ~/projects' match.
        """
        # Remove common flags (single dash + letters)
        import re
        normalized = re.sub(r"\s+-[a-zA-Z]+", "", cmd)
        # Collapse whitespace and strip trailing slashes from paths
        normalized = " ".join(normalized.split()).rstrip("/")
        return normalized.lower()

    def _get_repeated_command_warning(self) -> str | None:
        """Check recent commands for repetitive patterns and return a warning."""
        if len(self._recent_commands) < 2:
            return None

        # Look at last 10 commands for repeats
        recent = self._recent_commands[-10:]
        # Count (pattern, result_hash) occurrences
        from collections import Counter
        counts = Counter((pat, rh) for pat, rh, _ in recent)

        warnings = []
        for (pattern, _result_hash), count in counts.most_common(3):
            if count >= 2:
                warnings.append(f'  - "{pattern}" returned same output ({count} times)')

        if not warnings:
            return None

        return (
            "WARNING: You are REPEATING commands that return the same result:\n"
            + "\n".join(warnings)
            + "\nDo something DIFFERENT. If you know what's there, start working on it."
        )

    # ── Novelty Tracking ──────────────────────────────────────────────────

    def _is_novel_action(self, tool_name: str, params: dict[str, Any]) -> bool:
        """Check if this specific action has been done before in this session."""
        action_key = f"{tool_name}:{hash(frozenset(str(v) for v in params.values()))}"
        if action_key in self._used_actions:
            return False
        self._used_actions.add(action_key)
        return True

    # ── Helpers ───────────────────────────────────────────────────────────

    def _build_cognitive_context(
        self, memories: list[dict[str, Any]],
    ) -> CognitiveContext:
        """Build the cognitive context for LLM prompt injection."""
        return CognitiveContext(
            identity=self._identity.get_self_model(),
            emotions=self._emotions.get_dict(),
            drives=self._drives.get_state(),
            working_memory=self._working_memory.get_context_strings(5),
            relevant_memories=memories,
            current_mood=self._emotions.get_mood_summary(),
            active_goal=self._goals.get_goal_context(
                expression_active=self._drives.get_drive("expression").is_active,
            ),
            knowledge=self._current_knowledge,
            last_tool_name=self._last_tool_name,
            last_action_result=self._last_action_result,
            # Rendered by the records themselves, so the sentence the entity
            # reads in its perception summary and the one in its decision
            # prompt are the same sentence.
            arg_downgrade_note=(
                self._last_arg_downgrade.explain()
                if self._last_arg_downgrade is not None else None
            ),
            withheld_action_note=(
                self._last_withheld_action.explain()
                if self._last_withheld_action is not None else None
            ),
        )

    def _calculate_tick_rate(self) -> float:
        """Calculate adaptive tick rate based on arousal and drive state.

        High arousal / active drives -> faster ticking (more "awake")
        Low arousal / rest drive high -> slower ticking (contemplative/dreaming)
        Human interaction -> faster ticking (responsive)
        """
        cfg = self._consciousness_config
        arousal = self._emotions.get_state().arousal
        drive_arousal = self._drives.overall_arousal()
        rest_level = self._drives.get_drive("rest").value
        has_messages = not self._message_queue.empty()

        # Immediate response if messages pending
        if has_messages:
            return cfg.min_tick_rate

        # Blend arousal sources
        combined_arousal = (arousal * 0.5 + drive_arousal * 0.5)

        # Interpolate between min and max tick rate
        # High arousal -> min tick rate (fast), low arousal -> max tick rate (slow)
        tick_rate = cfg.max_tick_rate - combined_arousal * (cfg.max_tick_rate - cfg.min_tick_rate)

        # Rest drive pushes toward slower ticking
        if rest_level > 0.6:
            tick_rate = tick_rate * (1.0 + rest_level * 0.5)

        return max(cfg.min_tick_rate, min(cfg.max_tick_rate, tick_rate))

    def get_state(self) -> ConsciousnessState:
        """Get the full cognitive state snapshot."""
        active_drives = self._drives.get_active_drives()
        dominant = self._drives.get_dominant_drive()
        active_goal = self._goals.active_goal

        return ConsciousnessState(
            active_goal_id=active_goal.id if active_goal else None,
            active_goal_title=active_goal.title if active_goal else None,
            halted_by_kill_file=self._halted_by_kill_file,
            tick_number=self._tick_number,
            timestamp=time.time(),
            is_running=self._is_running,
            tick_rate=self._calculate_tick_rate(),
            drives=self._drives.get_state(),
            emotions=self._emotions.get_dict(),
            mood=self._emotions.get_mood_summary(),
            current_thought=self._current_thought.content if self._current_thought else None,
            last_action=self._last_decision.action_type if self._last_decision else None,
            last_action_result=self._last_action_result,
            active_drives=[d.name for d in active_drives],
            dominant_drive=dominant.name if dominant else None,
            identity=self._identity.get_self_model(),
            working_memory=self._working_memory.get_context_strings(5),
        )
