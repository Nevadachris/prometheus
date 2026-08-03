"""The goal layer — wanting, with an object.

Before this module, drives were objectless scalars: the entity was curious,
but not curious ABOUT anything. Goals are the intentionality layer that fixes
that. Drives select goals, goals generate actions, and memory retrieval keys
on the active goal — so pressure becomes pursuit instead of telemetry.

Three moving parts:

- `Goal` — one object of wanting: what it is, why it matters (which drives it
  serves, with weights), what is still unknown (open questions), what to do
  next (next actions), what it has produced (artifacts under ~/projects), and
  how pursuing it has FELT (valence history). The valence history is where
  signature #3 becomes real: outcomes change future pursuit, not just mood
  strings.
- `GoalStore` — SQLite persistence. Goals are a queryable collection with
  status filters and timestamps (see docs/DECISIONS.md), unlike the
  all-or-nothing self-state snapshot, which carries only goal *references*.
- `GoalSystem` — selection each think-tick (drive pressure × goal–drive
  affinity × staleness × valence), spawning under high novelty, frustration
  pausing, abandonment, completion, and review mode.

Observability: every goal mutation is a distinct JSONL event type
(`goal.spawned` / `goal.selected` / `goal.progress` / `goal.status_changed`,
plus `goal.spawn_suppressed` for a spawn the duplicate guard refused)
carrying before/after values and the reasoning or episode IDs that motivated
it. Per-cycle INFO lines are prefixed `[goal]`. A goal's `origin` is the
provenance analogue of a decision's `parse_path`: how the goal came to exist
(`llm_structured` / `heuristic_fallback` / `user_directive` / `api`).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from pydantic import BaseModel, Field

from prometheus.config import DirectivesConfig, GoalsConfig
from prometheus.core.drives import DriveSystem
from prometheus.core.execution import (
    demands_execution,
    documentation_payload,
    documentation_payload_params,
    is_execution_tool,
    ran_artifacts,
)
from prometheus.llm.base import LLMProvider, Message, MessageRole

if TYPE_CHECKING:  # pragma: no cover — typing only, no runtime import cycle
    from prometheus.core.directives import DirectiveAssessment

logger = logging.getLogger(__name__)

# The seven drives a goal's motivation may reference (mirrors DriveSystem).
KNOWN_DRIVES: tuple[str, ...] = (
    "curiosity", "social", "competence", "autonomy",
    "novelty", "rest", "expression",
)

# Paths under the entity's project workspace count as goal artifacts.
_PROJECT_PATH_RE = re.compile(r"(?:~|/home/[\w-]+)/projects/[\w~./-]*[\w/-]")

# Words shorter than this carry no signal for overlap heuristics.
_MIN_CONTENT_WORD_LEN = 4


class GoalStatus:
    """Constants for goal lifecycle states."""

    ACTIVE = "active"
    PAUSED = "paused"
    PENDING = "pending"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


VALID_STATUSES: frozenset[str] = frozenset({
    GoalStatus.ACTIVE, GoalStatus.PAUSED, GoalStatus.PENDING,
    GoalStatus.COMPLETED, GoalStatus.ABANDONED,
})

# Statuses that still belong to the entity's present (referenced from the
# self-state snapshot; completed/abandoned goals stay in SQLite as history).
LIVE_STATUSES: tuple[str, ...] = (
    GoalStatus.ACTIVE, GoalStatus.PAUSED, GoalStatus.PENDING,
)


class GoalOrigin:
    """How a goal came to exist — the goal layer's `parse_path`.

    One vocabulary, extended rather than paralleled: a directive goal is not a
    different kind of record with a different flag, it is a goal whose origin
    happens to be a person.
    """

    LLM_STRUCTURED = "llm_structured"
    HEURISTIC = "heuristic_fallback"
    USER_DIRECTIVE = "user_directive"
    API = "api"


class NextAction(BaseModel):
    """A concrete step toward a goal.

    `tool`/`tool_args` are optional: LLM-spawned actions usually carry only a
    description, and the circuit breaker derives executable args from the
    goal's content when it forces one.
    """

    description: str
    tool: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)


class ProgressEntry(BaseModel):
    """One recorded step of progress on a goal.

    The last three fields are Phase-D provenance for what progress the
    heuristic did NOT credit and why. They are additive with defaults, so
    progress entries written by earlier phases deserialize unchanged.
    """

    timestamp: float = Field(default_factory=time.time)
    tick_number: int = 0
    note: str = ""
    source: str = "action_outcome"
    artifacts_touched: list[str] = Field(default_factory=list)
    questions_addressed: list[str] = Field(default_factory=list)
    actions_done: list[str] = Field(default_factory=list)
    episode_ids: list[str] = Field(default_factory=list)

    artifacts_run: list[str] = Field(default_factory=list)
    """Runnable files this action actually executed — the difference between a
    script that exists and a script that works."""

    actions_withheld: list[str] = Field(default_factory=list)
    """Next actions left open because they ask for something to be RUN and
    this action described it instead. Writing an essay about a task no longer
    closes the task."""

    evidence_path: str = "action_text"
    """How the action's own text was read as evidence: `action_text` (all of
    it, as every phase before D did) or `restatement_excluded` (a documentation
    payload that was mostly the goal's own words handed back, so it counted as
    expression but not as progress). The progress layer's `parse_path`."""


class ValenceEntry(BaseModel):
    """How one action outcome felt while pursuing this goal.

    `valence` is the outcome appraisal's valence shift (±0.2ish scale) — the
    direct causal signal of the outcome, not the ambient mood it landed in.
    """

    timestamp: float = Field(default_factory=time.time)
    tick_number: int = 0
    valence: float = 0.0
    success: bool = True
    outcome: str = ""


class Goal(BaseModel):
    """One object of wanting."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    description: str = ""
    motivation: dict[str, float] = Field(default_factory=dict)
    """Drives served, with weights in [0, 1] — the goal–drive affinity."""
    status: str = GoalStatus.ACTIVE
    open_questions: list[str] = Field(default_factory=list)
    next_actions: list[NextAction] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    progress_log: list[ProgressEntry] = Field(default_factory=list)
    valence_history: list[ValenceEntry] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    ticks_invested: int = 0
    last_selected_tick: int = 0
    times_selected: int = 0
    times_paused: int = 0
    paused_at_tick: int = 0
    origin: str = ""
    """Provenance: how this goal came to exist — the goal-layer analogue of a
    decision's `parse_path`. See `GoalOrigin` (llm_structured /
    heuristic_fallback / user_directive / api)."""

    def recent_valence(self, window: int) -> float:
        """Mean valence of the last `window` outcomes (0.0 with no history)."""
        if not self.valence_history or window <= 0:
            return 0.0
        recent = self.valence_history[-window:]
        return sum(entry.valence for entry in recent) / len(recent)

    @property
    def artifacts_run(self) -> list[str]:
        """Artifacts of this goal that have actually executed, in first-run
        order.

        Derived from the progress log rather than stored as its own column:
        the fact is already recorded on every progress entry that produced it,
        and a second copy could disagree with the first. `artifacts` is what
        the goal has produced; this is the subset that works.
        """
        seen: list[str] = []
        for entry in self.progress_log:
            for path in entry.artifacts_run:
                if path not in seen:
                    seen.append(path)
        return seen

    def summary_dict(self) -> dict[str, Any]:
        """Compact representation for events and API listings."""
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "motivation": dict(self.motivation),
            "open_questions": len(self.open_questions),
            "next_actions": len(self.next_actions),
            "artifacts": len(self.artifacts),
            "artifacts_run": len(self.artifacts_run),
            "ticks_invested": self.ticks_invested,
            "times_selected": self.times_selected,
            "times_paused": self.times_paused,
            "recent_valence": round(self.recent_valence(5), 4),
            "origin": self.origin,
        }

    def panel_dict(self, valence_points: int = 20, preview: int = 3) -> dict[str, Any]:
        """What the Observer's Goals panel shows for one goal.

        `summary_dict` is the *event* shape — deliberately all counts, because
        it is written into every goal event's before/after and must stay small.
        This is the *display* shape: the same counters plus enough content to
        show what the goal is actually about, and the valence series behind the
        sparkline. Keys are additive, so a consumer of the summary keeps
        working.
        """
        return {
            **self.summary_dict(),
            "description": self.description,
            "questions": list(self.open_questions[:preview]),
            "actions": [action.description for action in self.next_actions[:preview]],
            "artifact_paths": list(self.artifacts[:preview]),
            "artifacts_run_paths": list(self.artifacts_run[:preview]),
            "valence_series": [
                round(entry.valence, 4)
                for entry in self.valence_history[-valence_points:]
            ],
            "progress_recent": [
                {
                    "tick_number": entry.tick_number,
                    "timestamp": entry.timestamp,
                    "note": entry.note,
                }
                for entry in self.progress_log[-preview:]
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_selected_tick": self.last_selected_tick,
        }


class GoalSelection(BaseModel):
    """Why a goal won selection this tick — logged so selection is auditable."""

    goal_id: str
    title: str
    score: float
    drive_alignment: float
    staleness_factor: float
    valence_factor: float
    competence_boost: float = 1.0
    directive_boost: float = 1.0
    """Multiplier applied to a goal the user asked for, decaying back to 1.0
    over `directives.boost_horizon_ticks` of investment."""


# ── Store ────────────────────────────────────────────────────────────────────


class GoalStore:
    """SQLite-backed persistence for goals.

    Goals are a queryable collection (status filters, timestamps), which is
    why they live in SQLite rather than the atomic self-state JSON document —
    see docs/DECISIONS.md. List-valued fields are stored as JSON columns; the
    queryable scalars get real columns and indexes.
    """

    def __init__(self, db_path: str | Path = "data/goals.db") -> None:
        self._db_path = str(db_path)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the loop owns all writes on the event-loop
        # thread, but API handlers (and their test clients) may read from a
        # worker thread. sqlite3's default serialized mode makes this safe.
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize the database schema."""
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS goals (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                motivation TEXT DEFAULT '{}',
                open_questions TEXT DEFAULT '[]',
                next_actions TEXT DEFAULT '[]',
                artifacts TEXT DEFAULT '[]',
                progress_log TEXT DEFAULT '[]',
                valence_history TEXT DEFAULT '[]',
                created_at REAL,
                updated_at REAL,
                ticks_invested INTEGER DEFAULT 0,
                last_selected_tick INTEGER DEFAULT 0,
                times_selected INTEGER DEFAULT 0,
                times_paused INTEGER DEFAULT 0,
                paused_at_tick INTEGER DEFAULT 0,
                origin TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_goals_status ON goals(status);
            CREATE INDEX IF NOT EXISTS idx_goals_updated ON goals(updated_at);
        """)
        self._conn.commit()

    def save(self, goal: Goal) -> None:
        """Insert or update a goal record."""
        self._conn.execute(
            """
            INSERT INTO goals (
                id, title, description, status, motivation, open_questions,
                next_actions, artifacts, progress_log, valence_history,
                created_at, updated_at, ticks_invested, last_selected_tick,
                times_selected, times_paused, paused_at_tick, origin
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                description=excluded.description,
                status=excluded.status,
                motivation=excluded.motivation,
                open_questions=excluded.open_questions,
                next_actions=excluded.next_actions,
                artifacts=excluded.artifacts,
                progress_log=excluded.progress_log,
                valence_history=excluded.valence_history,
                updated_at=excluded.updated_at,
                ticks_invested=excluded.ticks_invested,
                last_selected_tick=excluded.last_selected_tick,
                times_selected=excluded.times_selected,
                times_paused=excluded.times_paused,
                paused_at_tick=excluded.paused_at_tick,
                origin=excluded.origin
            """,
            (
                goal.id, goal.title, goal.description, goal.status,
                json.dumps(goal.motivation),
                json.dumps(goal.open_questions),
                json.dumps([a.model_dump() for a in goal.next_actions]),
                json.dumps(goal.artifacts),
                json.dumps([p.model_dump() for p in goal.progress_log]),
                json.dumps([v.model_dump() for v in goal.valence_history]),
                goal.created_at, goal.updated_at, goal.ticks_invested,
                goal.last_selected_tick, goal.times_selected,
                goal.times_paused, goal.paused_at_tick, goal.origin,
            ),
        )
        self._conn.commit()

    def get(self, goal_id: str) -> Goal | None:
        """Fetch one goal by ID, or None."""
        row = self._conn.execute(
            "SELECT * FROM goals WHERE id = ?", (goal_id,),
        ).fetchone()
        return self._row_to_goal(row) if row else None

    def list_goals(self, status: str | Iterable[str] | None = None) -> list[Goal]:
        """List goals, optionally filtered by one or more statuses.

        Ordered by updated_at descending (most recently touched first).
        """
        if status is None:
            rows = self._conn.execute(
                "SELECT * FROM goals ORDER BY updated_at DESC",
            ).fetchall()
        else:
            statuses = [status] if isinstance(status, str) else list(status)
            placeholders = ",".join("?" for _ in statuses)
            rows = self._conn.execute(
                f"SELECT * FROM goals WHERE status IN ({placeholders}) "
                f"ORDER BY updated_at DESC",
                statuses,
            ).fetchall()
        goals = []
        for row in rows:
            goal = self._row_to_goal(row)
            if goal is not None:
                goals.append(goal)
        return goals

    def count(self, status: str | Iterable[str] | None = None) -> int:
        """Count goals, optionally filtered by status."""
        if status is None:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM goals").fetchone()
        else:
            statuses = [status] if isinstance(status, str) else list(status)
            placeholders = ",".join("?" for _ in statuses)
            row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM goals WHERE status IN ({placeholders})",
                statuses,
            ).fetchone()
        return int(row["n"])

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()

    def _row_to_goal(self, row: sqlite3.Row) -> Goal | None:
        """Deserialize a row; a corrupt row is logged and skipped, never fatal."""
        try:
            return Goal(
                id=row["id"],
                title=row["title"],
                description=row["description"] or "",
                status=row["status"],
                motivation=json.loads(row["motivation"] or "{}"),
                open_questions=json.loads(row["open_questions"] or "[]"),
                next_actions=[
                    NextAction.model_validate(a)
                    for a in json.loads(row["next_actions"] or "[]")
                ],
                artifacts=json.loads(row["artifacts"] or "[]"),
                progress_log=[
                    ProgressEntry.model_validate(p)
                    for p in json.loads(row["progress_log"] or "[]")
                ],
                valence_history=[
                    ValenceEntry.model_validate(v)
                    for v in json.loads(row["valence_history"] or "[]")
                ],
                created_at=row["created_at"] or 0.0,
                updated_at=row["updated_at"] or 0.0,
                ticks_invested=row["ticks_invested"] or 0,
                last_selected_tick=row["last_selected_tick"] or 0,
                times_selected=row["times_selected"] or 0,
                times_paused=row["times_paused"] or 0,
                paused_at_tick=row["paused_at_tick"] or 0,
                origin=row["origin"] or "",
            )
        except Exception:
            logger.exception("[goal] corrupt goal row skipped id=%s", row["id"])
            return None


# ── Heuristics (module-level so they are independently testable) ────────────


def _content_words(text: str) -> set[str]:
    """Lowercased words long enough to carry meaning."""
    return {
        w for w in re.findall(r"[a-zA-Z_][a-zA-Z_'-]*", text.lower())
        if len(w) >= _MIN_CONTENT_WORD_LEN
    }


def word_overlap(needle: str, haystack: str) -> float:
    """Fraction of `needle`'s content words that appear in `haystack`."""
    words = _content_words(needle)
    if not words:
        return 0.0
    hay = _content_words(haystack)
    return len(words & hay) / len(words)


def text_similarity(a: str, b: str) -> float:
    """Symmetric content-word overlap (Jaccard) between two texts.

    `word_overlap` is deliberately directional — "how much of this question
    did that action address" — which is the wrong shape for duplicate
    detection: a two-word title sits entirely inside a longer one without the
    two naming the same goal. Jaccard is symmetric, so neither argument order
    nor length can inflate the score. Texts with no content words score 0.0:
    no signal is not evidence of duplication.
    """
    words_a = _content_words(a)
    words_b = _content_words(b)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def goal_similarity(
    title_a: str, description_a: str, title_b: str, description_b: str,
) -> float:
    """How near-identical two goals are, on [0, 1].

    The stronger of two readings: the titles alone, and the whole body
    (title + description). Either is enough on its own — two goals with the
    same title are the same object of wanting whatever their prose does, and
    a reworded title over a near-identical description is the same goal with a
    new label. The body comparison also covers heuristic-fallback goals, whose
    title is just the first sentence of their description.
    """
    return max(
        text_similarity(title_a, title_b),
        text_similarity(
            f"{title_a} {description_a}", f"{title_b} {description_b}",
        ),
    )


def is_restatement(payload: str, goal_text: str, threshold: float) -> bool:
    """Whether a written payload is mostly the goal's own words handed back.

    The self-evidence loop this closes was found while driving a directive
    goal end to end (see docs/DECISIONS.md, Phase B): the circuit breaker's
    forced `write_file` builds its file content out of the goal's title,
    description, open questions and next actions, and the progress heuristic
    then reads that content back as proof that those very questions and
    actions were resolved. The entity writes a note about the work and the
    note counts as the work — finding F2, in its purest form.

    `word_overlap` is used in its natural direction here: what fraction of the
    payload's content words the goal already contained. A payload that is
    almost entirely the goal's vocabulary carries no new information about the
    world, whoever wrote it; a genuinely new piece of writing does, and still
    counts as evidence exactly as it always did.

    Args:
        payload: The prose the entity wrote.
        goal_text: The goal's own words (title, description, questions, steps).
        threshold: Fraction of the payload that must be the goal's own words.
            Above 1.0 disables the guard, since a fraction cannot reach it.

    Returns:
        True when the payload should not count as evidence of progress.
    """
    if not payload.strip() or threshold > 1.0:
        return False
    return word_overlap(payload, goal_text) >= threshold


def goal_own_text(goal: Goal) -> str:
    """Everything the goal says about itself, as one string."""
    return " ".join([
        goal.title,
        goal.description,
        " ".join(goal.open_questions),
        " ".join(a.description for a in goal.next_actions),
    ])


def extract_project_artifacts(*texts: str) -> list[str]:
    """Pull ~/projects paths out of tool args and outputs, deduplicated."""
    found: list[str] = []
    for text in texts:
        for match in _PROJECT_PATH_RE.findall(text or ""):
            cleaned = match.rstrip("/.")
            if cleaned and cleaned not in found:
                found.append(cleaned)
    return found


def compress_query(text: str, max_words: int = 8, max_chars: int = 90) -> str:
    """Compress goal text into a short, human-style search query."""
    words = re.findall(r"[\w'-]+", text)
    query = " ".join(words[:max_words])
    return query[:max_chars].strip()


# ── System ───────────────────────────────────────────────────────────────────


GOAL_SPAWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "next_actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "tool": {"type": "string"},
                },
                "required": ["description"],
            },
        },
        "drives_served": {
            "type": "object",
            "properties": {name: {"type": "number"} for name in KNOWN_DRIVES},
        },
    },
    "required": ["title", "description", "next_actions"],
}


class GoalSystem:
    """Selection, spawning, valence coupling, and lifecycle for goals.

    The consciousness loop calls into this once per think-tick (selection,
    possibly a spawn) and once per action outcome (progress + valence). All
    mutations are persisted immediately and emitted as JSONL events.
    """

    def __init__(
        self,
        config: GoalsConfig,
        store: GoalStore | None = None,
        llm: LLMProvider | None = None,
        event_logger: Any = None,
        event_bus: Any = None,
        directives: DirectivesConfig | None = None,
    ) -> None:
        self._config = config
        # The directive channel's knobs live here because two of them are goal
        # decisions: whether a directive goal is subject to review mode, and how
        # hard it outranks self-spawned goals in selection.
        self._directives = directives or DirectivesConfig()
        self._store = store or GoalStore(config.db_path)
        self._llm = llm
        self._event_logger = event_logger
        self._event_bus = event_bus
        self._active_goal: Goal | None = None
        self._last_spawn_tick: int = 0

    # ── Accessors ─────────────────────────────────────────────────────────

    @property
    def store(self) -> GoalStore:
        """The underlying goal store."""
        return self._store

    @property
    def active_goal(self) -> Goal | None:
        """The goal currently shaping ticks, if any."""
        return self._active_goal

    @property
    def active_goal_id(self) -> str | None:
        """ID of the currently selected goal, for decision tagging."""
        return self._active_goal.id if self._active_goal else None

    @property
    def last_spawn_tick(self) -> int:
        """Tick of the most recent spawn (for snapshot bookkeeping)."""
        return self._last_spawn_tick

    def get_goal_context(self, expression_active: bool = False) -> dict[str, Any] | None:
        """Compact active-goal context for prompt injection.

        Args:
            expression_active: Whether the expression drive is above threshold,
                which favors publishing/journaling about the goal.

        Returns:
            Dict with the fields the prompt builder renders, or None.
        """
        goal = self._active_goal
        if goal is None:
            return None
        top_action = goal.next_actions[0] if goal.next_actions else None
        return {
            "id": goal.id,
            "title": goal.title,
            "description": goal.description,
            "open_questions": list(goal.open_questions[:3]),
            "next_actions": [a.description for a in goal.next_actions[:3]],
            "artifacts": list(goal.artifacts[:5]),
            "artifacts_run": list(goal.artifacts_run[:5]),
            "ticks_invested": goal.ticks_invested,
            "recent_valence": goal.recent_valence(self._config.valence_window),
            "expression_hint": expression_active,
            # The entity is told, at the point where it picks a tool, that its
            # top step will not close by being written about. Without this the
            # new rule is only visible as a step that mysteriously never
            # completes — the F3 failure mode wearing different clothes.
            "top_action_demands_execution": bool(
                top_action is not None
                and self._config.require_execution_evidence
                and demands_execution(top_action.description, top_action.tool)
            ),
        }

    # ── Snapshot continuity (refs live in the self-state snapshot) ────────

    def capture_refs(self) -> dict[str, Any]:
        """Goal references for the self-state snapshot (records stay in SQLite)."""
        live_ids = [g.id for g in self._store.list_goals(LIVE_STATUSES)]
        return {
            "active_goal_id": self.active_goal_id,
            "goal_ids": live_ids,
            "last_spawn_tick": self._last_spawn_tick,
        }

    def restore_refs(
        self, active_goal_id: str | None, last_spawn_tick: int = 0,
    ) -> Goal | None:
        """Reattach to the goal that was active when the snapshot was taken.

        Selection is recomputed every think-tick from the SQLite store, so
        this only seeds continuity: the restored goal shapes the very first
        tick instead of the entity waking objectless.

        Returns:
            The reattached goal, or None if it no longer exists or is no
            longer selectable.
        """
        self._last_spawn_tick = max(0, int(last_spawn_tick or 0))
        if not active_goal_id:
            return None
        goal = self._store.get(active_goal_id)
        if goal is None or goal.status != GoalStatus.ACTIVE:
            logger.info(
                "[goal] restored active_goal_id=%s not selectable (status=%s)",
                active_goal_id, goal.status if goal else "missing",
            )
            return None
        self._active_goal = goal
        logger.info(
            "[goal] continuity restored id=%s title=%r ticks_invested=%d",
            goal.id, goal.title, goal.ticks_invested,
        )
        return goal

    # ── Selection ─────────────────────────────────────────────────────────

    async def select_goal(
        self, tick_number: int, drives: DriveSystem,
    ) -> Goal | None:
        """Pick the goal that shapes this think-tick.

        Score = drive pressure × goal–drive affinity × staleness × valence,
        with a deepening boost for the most-invested goal while competence is
        active. Also wakes frustration-paused goals whose cooldown elapsed.

        Args:
            tick_number: Current consciousness tick.
            drives: Live drive system (pressure source).

        Returns:
            The selected goal, or None when no goal is selectable.
        """
        await self._reactivate_cooled_paused_goals(tick_number)

        candidates = self._store.list_goals(GoalStatus.ACTIVE)
        if not candidates:
            previous_id = self.active_goal_id
            self._active_goal = None
            if previous_id is not None:
                logger.info("[goal] selection: no selectable goals (was %s)", previous_id)
            return None

        drive_state = drives.get_state()
        competence_active = drives.get_drive("competence").is_active
        most_invested_id: str | None = None
        if competence_active:
            most_invested = max(candidates, key=lambda g: g.ticks_invested)
            if most_invested.ticks_invested > 0:
                most_invested_id = most_invested.id

        scored: list[tuple[float, Goal, GoalSelection]] = []
        for goal in candidates:
            selection = self._score_goal(
                goal, drive_state, tick_number,
                deepen=goal.id == most_invested_id,
            )
            scored.append((selection.score, goal, selection))

        # Deterministic tie-break: score, then investment, then age.
        scored.sort(key=lambda item: (item[0], item[1].ticks_invested, -item[1].created_at), reverse=True)
        _, winner, selection = scored[0]

        changed = self.active_goal_id != winner.id
        winner.times_selected += 1
        winner.ticks_invested += 1
        winner.last_selected_tick = tick_number
        winner.updated_at = time.time()
        self._store.save(winner)
        self._active_goal = winner

        logger.info(
            "[goal] selected id=%s title=%r score=%.3f align=%.3f stale=%.2f "
            "valence=%.2f deepen=%.2f candidates=%d%s",
            winner.id, winner.title[:60], selection.score,
            selection.drive_alignment, selection.staleness_factor,
            selection.valence_factor, selection.competence_boost,
            len(candidates), " CHANGED" if changed else "",
        )
        if changed:
            await self._log_event(
                "selected",
                goal=winner,
                reason="selection",
                data={
                    "tick_number": tick_number,
                    "selection": selection.model_dump(),
                    "candidates": [s.model_dump() for _, _, s in scored],
                },
            )
        return winner

    def _score_goal(
        self,
        goal: Goal,
        drive_state: dict[str, float],
        tick_number: int,
        deepen: bool = False,
    ) -> GoalSelection:
        """Compute one goal's selection score and its breakdown."""
        cfg = self._config

        # Drive pressure × affinity: weighted mean of the drive values this
        # goal serves. A goal with no recorded motivation gets a discounted
        # mean pressure so it can still surface, but never outcompetes a goal
        # that actually serves the current pressure.
        weights = {
            name: max(0.0, min(1.0, w))
            for name, w in goal.motivation.items()
            if name in drive_state
        }
        total_weight = sum(weights.values())
        if total_weight > 0:
            alignment = sum(
                drive_state[name] * w for name, w in weights.items()
            ) / total_weight
        else:
            alignment = (
                sum(drive_state.values()) / len(drive_state) * 0.5
                if drive_state else 0.0
            )

        # Staleness: goals not selected recently get a rotation boost.
        ticks_since = max(0, tick_number - goal.last_selected_tick)
        staleness = 1.0 + cfg.staleness_weight * min(
            1.0, ticks_since / max(1, cfg.staleness_horizon_ticks),
        )

        # Valence: sustained positive outcomes reinforce, negative suppress.
        recent = goal.recent_valence(cfg.valence_window)
        valence_factor = max(0.25, min(1.75, 1.0 + cfg.valence_gain * recent))

        boost = cfg.competence_deepen_boost if deepen else 1.0
        directive_boost = self._directive_boost(goal)
        score = alignment * staleness * valence_factor * boost * directive_boost

        return GoalSelection(
            goal_id=goal.id,
            title=goal.title,
            score=score,
            drive_alignment=alignment,
            staleness_factor=staleness,
            valence_factor=valence_factor,
            competence_boost=boost,
            directive_boost=directive_boost,
        )

    def _directive_boost(self, goal: Goal) -> float:
        """How hard a user-directed goal outranks the entity's own wanting.

        The point of the boost is promptness — a directive should shape the next
        tick rather than queue behind whatever the entity happened to spawn for
        itself — so it decays with the attention the goal has already had, back
        to parity over `boost_horizon_ticks` of investment. A permanent boost
        would be a different claim: that what the operator asked for always
        matters more than anything the entity wants, forever, which would
        quietly disable the intentionality layer rather than direct it.
        """
        cfg = self._directives
        if goal.origin != GoalOrigin.USER_DIRECTIVE or cfg.selection_boost <= 1.0:
            return 1.0
        horizon = cfg.boost_horizon_ticks
        if horizon <= 0:
            return cfg.selection_boost
        decay = max(0.0, 1.0 - goal.ticks_invested / horizon)
        return 1.0 + (cfg.selection_boost - 1.0) * decay

    async def _reactivate_cooled_paused_goals(self, tick_number: int) -> None:
        """Wake paused goals whose frustration cooldown has elapsed."""
        for goal in self._store.list_goals(GoalStatus.PAUSED):
            cooled = tick_number - goal.paused_at_tick >= self._config.pause_cooldown_ticks
            if cooled:
                await self._change_status(
                    goal, GoalStatus.ACTIVE,
                    reason="pause_cooldown_elapsed",
                    tick_number=tick_number,
                )

    # ── Spawning ──────────────────────────────────────────────────────────

    def can_spawn(
        self,
        tick_number: int,
        drives: DriveSystem,
        title: str = "",
        description: str = "",
    ) -> bool:
        """Whether spawn conditions hold this tick.

        High novelty may spawn a new goal while ACTIVE+PENDING goals are below
        `max_active_goals` (pending goals count against the cap so review mode
        cannot become a spawn amplifier) and the spawn cooldown has elapsed.
        Bootstrap exception: with no live goals at all, any active drive may
        spawn — intentionality needs an object before it needs restraint.

        The candidate text is the duplicate guard, and it only exists after
        generation — so the pre-generation call (no candidate) answers "may the
        entity want something new", and the post-generation call answers "is
        this a thing it already wants". A candidate too similar to a live goal
        is refused: without this, a model that keeps returning the same spawn
        payload fills every slot with near-identical goals, and selection then
        thrashes between them because staleness penalizes whichever was just
        picked.

        Args:
            tick_number: Current consciousness tick.
            drives: Live drive system.
            title: Candidate goal title, once one exists.
            description: Candidate goal description, once one exists.

        Returns:
            True if a goal may be spawned (and, given a candidate, if that
            candidate is not one the entity already has).
        """
        if self._last_spawn_tick > 0 and (
            tick_number - self._last_spawn_tick < self._config.spawn_cooldown_ticks
        ):
            return False
        live_count = self._store.count((GoalStatus.ACTIVE, GoalStatus.PENDING))
        if live_count >= self._config.max_active_goals:
            return False
        if (title or description) and self.find_duplicate(title, description):
            return False
        if live_count == 0:
            return drives.any_drive_active()
        return drives.get_drive("novelty").is_active

    def find_duplicate(
        self, title: str, description: str = "",
    ) -> tuple[Goal, float] | None:
        """The live goal a candidate duplicates, with its similarity score.

        Compared against ACTIVE, PENDING and PAUSED goals — the entity's
        present. PAUSED matters most: a paused goal's slot is deliberately free
        (Phase 2), so without it here the entity would pause a goal for
        frustration and immediately spawn its twin, routing straight around the
        frustration mechanism. COMPLETED and ABANDONED goals are history, and
        returning to something once finished or given up on is a real choice,
        not a duplicate.

        Returns:
            `(goal, similarity)` for the closest live goal at or above
            `duplicate_similarity_threshold`, or None.
        """
        threshold = self._config.duplicate_similarity_threshold
        best: tuple[Goal, float] | None = None
        for existing in self._store.list_goals(LIVE_STATUSES):
            score = goal_similarity(
                title, description, existing.title, existing.description,
            )
            if score >= threshold and (best is None or score > best[1]):
                best = (existing, score)
        return best

    async def maybe_spawn_goal(
        self,
        tick_number: int,
        drives: DriveSystem,
        thought_content: str,
        perception_summary: str = "",
        available_tools: Iterable[str] = (),
    ) -> Goal | None:
        """Spawn a goal from the current monologue, if conditions allow.

        Uses the LLM's structured output, falling back to a heuristic goal
        built from the thought — the same two-tier defense the decision engine
        uses, because a silent spawn failure would leave wanting objectless.

        Args:
            tick_number: Current consciousness tick.
            drives: Live drive system.
            thought_content: The monologue that motivates the goal.
            perception_summary: Current perception context.
            available_tools: Valid tool names for next_action validation.

        Returns:
            The spawned goal, or None if conditions do not hold.
        """
        if not self.can_spawn(tick_number, drives):
            return None
        if not thought_content.strip():
            return None

        goal = await self._generate_goal(
            drives, thought_content, perception_summary, set(available_tools),
        )

        # Second gate, now that there is something to compare: a candidate too
        # similar to a goal the entity already has is not a new object of
        # wanting. The cooldown restarts either way — the attempt already cost
        # a generation, and without that a model stuck on one payload would
        # spend one every think-tick for as long as novelty stayed high.
        if not self.can_spawn(
            tick_number, drives, title=goal.title, description=goal.description,
        ):
            await self._log_spawn_suppressed(
                tick_number, goal,
                motivation={"motivated_by_thought": thought_content[:500]},
                source="novelty_spawn",
            )
            self._last_spawn_tick = tick_number
            return None

        goal.status = (
            GoalStatus.PENDING if self._config.review_mode else GoalStatus.ACTIVE
        )
        self._store.save(goal)
        self._last_spawn_tick = tick_number

        logger.info(
            "[goal] spawned id=%s title=%r status=%s origin=%s questions=%d actions=%d",
            goal.id, goal.title[:60], goal.status, goal.origin,
            len(goal.open_questions), len(goal.next_actions),
        )
        await self._log_event(
            "spawned",
            goal=goal,
            reason=goal.origin,
            before=None,
            data={
                "tick_number": tick_number,
                "motivated_by_thought": thought_content[:500],
                "perception": perception_summary[:300],
                "goal": {
                    "title": goal.title,
                    "description": goal.description,
                    "motivation": goal.motivation,
                    "open_questions": goal.open_questions,
                    "next_actions": [a.model_dump() for a in goal.next_actions],
                    "status": goal.status,
                },
            },
        )
        return goal

    async def _log_spawn_suppressed(
        self,
        tick_number: int,
        candidate: Goal,
        motivation: dict[str, Any],
        source: str = "novelty_spawn",
    ) -> Goal | None:
        """Record a spawn the duplicate guard refused.

        The event is filed against the goal that already exists: nothing about
        it changed, but it is the reason the candidate did not become a goal,
        and a log that shows only successful spawns cannot answer "how often
        did the model try to want the same thing twice".

        Args:
            tick_number: Current consciousness tick.
            candidate: The goal that was not created.
            motivation: What motivated the attempt — the monologue for a novelty
                spawn, the message and its assessment for a directive.
            source: Which spawn path was refused.

        Returns:
            The live goal the candidate duplicates, or None when the refusal
            could not be attributed to one.
        """
        found = self.find_duplicate(candidate.title, candidate.description)
        if found is None:
            # The store is readable (and writable, via approve/reject) from API
            # handlers, so a gate can change between the two `can_spawn` calls.
            # Nothing to attribute the suppression to; say so and move on.
            logger.info(
                "[goal] spawn refused after generation source=%s title=%r origin=%s "
                "(conditions changed; no duplicate found)",
                source, candidate.title[:60], candidate.origin,
            )
            return None

        existing, score = found
        logger.info(
            "[goal] spawn suppressed as duplicate source=%s similarity=%.2f "
            "threshold=%.2f candidate=%r origin=%s duplicates id=%s title=%r",
            source, score, self._config.duplicate_similarity_threshold,
            candidate.title[:60], candidate.origin, existing.id,
            existing.title[:60],
        )
        await self._log_event(
            "spawn_suppressed",
            goal=existing,
            reason="duplicate_of_live_goal",
            before=None,
            data={
                "tick_number": tick_number,
                "spawn_source": source,
                "similarity": round(score, 4),
                "threshold": self._config.duplicate_similarity_threshold,
                **motivation,
                "candidate": {
                    "title": candidate.title,
                    "description": candidate.description,
                    "origin": candidate.origin,
                    "open_questions": candidate.open_questions,
                    "next_actions": [
                        a.model_dump() for a in candidate.next_actions
                    ],
                },
            },
        )
        return existing

    # ── The directive channel (user instructions become goals) ────────────

    async def spawn_directive_goal(
        self,
        assessment: DirectiveAssessment,
        *,
        tick_number: int,
        drives: DriveSystem | None = None,
    ) -> tuple[Goal | None, str]:
        """Turn an accepted user instruction into a goal.

        This is the second spawn path in the system, and it deliberately does
        not reuse `can_spawn`'s gates wholesale — those gates all answer "may
        the entity want something NEW of its own accord", which is not the
        question a directive poses:

        - **The novelty gate is bypassed.** The user asking is the reason; a
          directive that had to wait for the novelty drive to rise would be the
          F1 defect with extra steps.
        - **The spawn cooldown is bypassed and not restarted.** It paces the
          entity's self-spawning; a person is not paced by it, and consuming it
          here would let one instruction silence the next.
        - **`max_active_goals` is bypassed.** The cap bounds how many things the
          entity may want at once, not how many things it may be told. A store
          that refuses the operator at three goals cannot be directed, which is
          the whole defect.
        - **The duplicate guard applies unchanged.** Telling the entity the same
          thing twice should reinforce one goal, not create a second, and the
          guard is also what bounds the bypasses above.

        Args:
            assessment: The accepted classification, carrying the goal content
                derived from the directive text.
            tick_number: Current consciousness tick.
            drives: Live drive system, used only to fill in a motivation when
                the classifier did not name one.

        Returns:
            `(goal, outcome)` where outcome is `goal_spawned`,
            `duplicate_suppressed` or `not_a_directive`.
        """
        if not assessment.accepted(self._directives.min_confidence):
            return None, "not_a_directive"

        candidate = self._goal_from_directive(assessment, drives)

        duplicate = self.find_duplicate(candidate.title, candidate.description)
        if duplicate is not None:
            await self._log_spawn_suppressed(
                tick_number, candidate,
                motivation={
                    "motivated_by_message": assessment.message[:500],
                    "directive": assessment.audit_dict(),
                },
                source="user_directive",
            )
            return None, "duplicate_suppressed"

        # Review mode is a brake on the entity's own wanting. A directive is the
        # operator's instruction, so it is exempt unless the operator says
        # otherwise — see docs/DECISIONS.md.
        reviewed = self._config.review_mode and self._directives.require_review
        candidate.status = GoalStatus.PENDING if reviewed else GoalStatus.ACTIVE
        self._store.save(candidate)

        logger.info(
            "[goal] directive spawned id=%s title=%r status=%s path=%s "
            "confidence=%.2f actions=%d criteria=%d",
            candidate.id, candidate.title[:60], candidate.status,
            assessment.detection_path, assessment.confidence,
            len(candidate.next_actions), len(candidate.open_questions),
        )
        await self._log_event(
            "spawned",
            goal=candidate,
            reason=GoalOrigin.USER_DIRECTIVE,
            before=None,
            data={
                "tick_number": tick_number,
                "spawn_source": "user_directive",
                "motivated_by_message": assessment.message[:500],
                "directive": assessment.audit_dict(),
                "review_exempt": self._config.review_mode and not reviewed,
                "goal": {
                    "title": candidate.title,
                    "description": candidate.description,
                    "motivation": candidate.motivation,
                    "open_questions": candidate.open_questions,
                    "next_actions": [
                        a.model_dump() for a in candidate.next_actions
                    ],
                    "status": candidate.status,
                },
            },
        )
        return candidate, "goal_spawned"

    def _goal_from_directive(
        self, assessment: DirectiveAssessment, drives: DriveSystem | None,
    ) -> Goal:
        """Build (but do not persist) the goal an accepted directive describes.

        Completion criteria become `open_questions`. That is not a rename of
        convenience: the existing completion rule is "no open questions, no next
        actions, and at least one success", so the questions list already IS the
        set of conditions a goal must resolve to be done. A parallel
        `completion_criteria` field would either duplicate that rule or sit
        unread, and unread fields are the defect this codebase was built to
        clear out.
        """
        motivation = {
            name: weight
            for name, weight in assessment.drives_served.items()
            if name in KNOWN_DRIVES and weight > 0
        }
        if not motivation:
            # Carrying out a concrete instruction is competence work, and it
            # came from a person — but what makes a directive win selection is
            # the boost, not a flattering affinity.
            motivation = {"competence": 1.0, "social": 0.6}
            if drives is not None:
                dominant = drives.get_dominant_drive()
                if dominant is not None and dominant.name not in motivation:
                    motivation[dominant.name] = 0.4

        title = assessment.title.strip() or assessment.message[:100].strip()
        return Goal(
            title=title[:120] or "Carry out the operator's instruction",
            description=(assessment.description or assessment.message)[:1000],
            motivation=motivation,
            open_questions=list(assessment.completion_criteria),
            next_actions=assessment.goal_actions(),
            origin=GoalOrigin.USER_DIRECTIVE,
        )

    async def _generate_goal(
        self,
        drives: DriveSystem,
        thought_content: str,
        perception_summary: str,
        valid_tools: set[str],
    ) -> Goal:
        """Produce a Goal from context: LLM structured output, else heuristic."""
        if self._llm is not None:
            try:
                result = await self._llm.generate_structured(
                    self._build_spawn_messages(
                        drives, thought_content, perception_summary, valid_tools,
                    ),
                    schema=GOAL_SPAWN_SCHEMA,
                )
                goal = self._goal_from_spawn_result(result, drives, valid_tools)
                if goal is not None:
                    return goal
                logger.warning(
                    "[goal] structured spawn returned unusable payload; "
                    "falling back to heuristic goal",
                )
            except Exception as exc:
                logger.warning(
                    "[goal] structured spawn failed (%s); falling back to "
                    "heuristic goal", exc,
                )
        return self._heuristic_goal(drives, thought_content, perception_summary)

    def _build_spawn_messages(
        self,
        drives: DriveSystem,
        thought_content: str,
        perception_summary: str,
        valid_tools: set[str],
    ) -> list[Message]:
        """Build the LLM messages for goal spawning."""
        drive_lines = "\n".join(
            f"  - {name}: {value:.2f}"
            for name, value in sorted(
                drives.get_state().items(), key=lambda item: item[1], reverse=True,
            )
        )
        tool_line = ", ".join(sorted(valid_tools)) if valid_tools else "none"
        system = (
            "You are an autonomous digital entity deciding what to pursue. "
            "You turn a passing thought into ONE concrete, self-chosen goal "
            "you can make real progress on with your own tools, over hours or "
            "days. Prefer goals that produce tangible artifacts in ~/projects."
        )
        user = (
            f"Your current thought:\n{thought_content}\n\n"
            f"Current perceptions:\n{perception_summary or 'nothing notable'}\n\n"
            f"Your current drive levels:\n{drive_lines}\n\n"
            f"Tools you can use: {tool_line}\n\n"
            "Define ONE goal. Respond with JSON only, in this exact shape:\n"
            '{"title": "short goal name", '
            '"description": "2-3 sentences on what and why", '
            '"open_questions": ["question you need to answer", ...], '
            '"next_actions": [{"description": "concrete first step", '
            '"tool": "tool_name"}, ...], '
            '"drives_served": {"curiosity": 0.8, "competence": 0.5}}\n\n'
            "Rules:\n"
            "- title under 12 words; description under 60 words\n"
            "- 1-4 open_questions, 1-4 next_actions, most important first\n"
            "- next_actions must be doable with the listed tools\n"
            "- drives_served weights are 0.0-1.0 for the drives this goal "
            "genuinely serves\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    def _goal_from_spawn_result(
        self,
        result: dict[str, Any],
        drives: DriveSystem,
        valid_tools: set[str],
    ) -> Goal | None:
        """Validate a structured spawn payload into a Goal, or None if unusable."""
        if not isinstance(result, dict):
            return None
        title = str(result.get("title") or "").strip()
        description = str(result.get("description") or "").strip()
        if not title or not description:
            return None

        raw_questions = result.get("open_questions") or []
        open_questions = [
            str(q).strip() for q in raw_questions if str(q).strip()
        ][:4] if isinstance(raw_questions, list) else []

        next_actions: list[NextAction] = []
        raw_actions = result.get("next_actions") or []
        if isinstance(raw_actions, list):
            for raw in raw_actions[:4]:
                if isinstance(raw, str) and raw.strip():
                    next_actions.append(NextAction(description=raw.strip()))
                elif isinstance(raw, dict):
                    desc = str(raw.get("description") or "").strip()
                    if not desc:
                        continue
                    tool = raw.get("tool")
                    tool = str(tool) if tool and str(tool) in valid_tools else None
                    next_actions.append(NextAction(description=desc, tool=tool))
        if not next_actions:
            return None

        motivation: dict[str, float] = {}
        raw_motivation = result.get("drives_served") or {}
        if isinstance(raw_motivation, dict):
            for name, weight in raw_motivation.items():
                if name in KNOWN_DRIVES:
                    try:
                        motivation[name] = max(0.0, min(1.0, float(weight)))
                    except (TypeError, ValueError):
                        continue
        motivation = {k: v for k, v in motivation.items() if v > 0}
        if not motivation:
            motivation = self._default_motivation(drives)

        return Goal(
            title=title[:120],
            description=description[:1000],
            motivation=motivation,
            open_questions=open_questions,
            next_actions=next_actions,
            origin=GoalOrigin.LLM_STRUCTURED,
        )

    def _heuristic_goal(
        self,
        drives: DriveSystem,
        thought_content: str,
        perception_summary: str,
    ) -> Goal:
        """Build a goal directly from the monologue when the LLM path fails.

        The thought is the entity's own content, so a goal derived from it is
        still honest intentionality — just less structured. Its provenance is
        recorded so runs can distinguish the two spawn paths.
        """
        first_sentence = re.split(r"(?<=[.!?])\s+", thought_content.strip())[0]
        title = first_sentence[:80].strip() or "Pursue the current thread"
        return Goal(
            title=title,
            description=thought_content[:600],
            motivation=self._default_motivation(drives),
            open_questions=[],
            next_actions=[
                NextAction(
                    description=(
                        "Explore this further and produce something concrete "
                        "under ~/projects"
                    ),
                ),
            ],
            origin=GoalOrigin.HEURISTIC,
        )

    def _default_motivation(self, drives: DriveSystem) -> dict[str, float]:
        """Motivation when none was provided: dominant drive plus novelty."""
        dominant = drives.get_dominant_drive()
        motivation = {"novelty": 0.5}
        if dominant is not None:
            motivation[dominant.name] = 1.0
        else:
            state = drives.get_state()
            if state:
                highest = max(state.items(), key=lambda item: item[1])[0]
                motivation[highest] = 1.0
        return motivation

    # ── Outcome coupling (valence + progress) ─────────────────────────────

    async def record_outcome(
        self,
        goal: Goal,
        *,
        tick_number: int,
        tool_name: str | None,
        tool_args: dict[str, Any] | None,
        success: bool,
        outcome_text: str,
        valence: float,
        episode_ids: list[str] | None = None,
    ) -> Goal:
        """Couple an action outcome back into the goal it served.

        Appends to valence_history (signature #3: outcomes change future
        pursuit), extracts artifacts touched and questions addressed into the
        progress log, marks matching next_actions done, and applies the
        frustration-pause / abandonment / completion criteria.

        Args:
            goal: The goal that shaped this tick.
            tick_number: Current consciousness tick.
            tool_name: Tool the action used, if any.
            tool_args: The action's arguments.
            success: Whether the action succeeded.
            outcome_text: The action result text.
            valence: The outcome appraisal's valence shift.
            episode_ids: Episodic memory IDs recording this outcome.

        Returns:
            The updated goal (fresh from the store).
        """
        # Work on the stored record so we never clobber concurrent updates.
        stored = self._store.get(goal.id)
        if stored is None:
            return goal
        goal = stored
        before_summary = goal.summary_dict()

        goal.valence_history.append(ValenceEntry(
            tick_number=tick_number,
            valence=valence,
            success=success,
            outcome=outcome_text[:200],
        ))
        # Keep history bounded; selection only reads the recent window.
        goal.valence_history = goal.valence_history[-100:]

        args_text = " ".join(str(v) for v in (tool_args or {}).values())

        # What the entity wrote is evidence of expression; it is only evidence
        # about the WORLD when it says something the goal did not already say.
        # A documentation payload that is mostly the goal's own words back is
        # excluded from the evidence text — the write still happened, still
        # counts as a progress entry, and still satisfied expression.
        payload = documentation_payload(tool_name, tool_args)
        restated = is_restatement(
            payload, goal_own_text(goal), self._config.restatement_overlap_threshold,
        )
        # `claim_text` is everything the action said about itself, and answers
        # "did this action look like it finished that step". `evidence_text`
        # is what may actually close one. They differ only for a self-citing
        # write, which is how a documented substitution stays countable
        # instead of vanishing into "nothing matched".
        claim_text = f"{tool_name or ''} {args_text} {outcome_text[:500]}"
        if restated:
            # Excluded by parameter NAME, not by comparing values: a tool with
            # two payload parameters would otherwise match neither.
            authored = set(documentation_payload_params(tool_name))
            evidence_args = " ".join(
                str(v) for k, v in (tool_args or {}).items() if k not in authored
            )
            evidence_text = f"{tool_name or ''} {evidence_args} {outcome_text[:500]}"
        else:
            evidence_text = claim_text

        touched = extract_project_artifacts(args_text, outcome_text[:500])
        new_artifacts = [a for a in touched if a not in goal.artifacts]
        goal.artifacts.extend(new_artifacts)

        # Artifacts that RAN: the strongest competence evidence available from
        # outside the entity. Recorded whether or not they were already known,
        # because "this file exists" and "this file works" are different facts.
        artifacts_ran = ran_artifacts(tool_name, tool_args) if success else []

        addressed: list[str] = []
        if success:
            remaining: list[str] = []
            for question in goal.open_questions:
                if word_overlap(question, evidence_text) >= 0.6:
                    addressed.append(question)
                else:
                    remaining.append(question)
            goal.open_questions = remaining

        actions_done: list[str] = []
        actions_withheld: list[str] = []
        if success and tool_name:
            remaining_actions: list[NextAction] = []
            for action in goal.next_actions:
                tool_match = action.tool == tool_name
                claimed = (
                    tool_match
                    or word_overlap(action.description, claim_text) >= 0.6
                )
                if not claimed:
                    remaining_actions.append(action)
                    continue
                # A step that asks for something to be RUN is not done because
                # something was written about it. This is the tool-match rule
                # from Build Plan 1 Phase 2, narrowed in the direction it was
                # always biased: it can now only refuse to close a step, never
                # close one it did not before.
                if (self._config.require_execution_evidence
                        and demands_execution(action.description, action.tool)
                        and not is_execution_tool(tool_name)):
                    actions_withheld.append(action.description)
                    remaining_actions.append(action)
                    continue
                credited = (
                    tool_match
                    or word_overlap(action.description, evidence_text) >= 0.6
                )
                if not credited:
                    # It only looked finished because the write handed the
                    # goal its own words back.
                    remaining_actions.append(action)
                    continue
                actions_done.append(action.description)
            goal.next_actions = remaining_actions

        entry = ProgressEntry(
            tick_number=tick_number,
            note=(
                f"Used {tool_name or 'no tool'} "
                f"({'ok' if success else 'failed'}): {outcome_text[:150]}"
            ),
            source="action_outcome",
            artifacts_touched=new_artifacts,
            questions_addressed=addressed,
            actions_done=actions_done,
            episode_ids=list(episode_ids or []),
            artifacts_run=artifacts_ran,
            actions_withheld=actions_withheld,
            evidence_path=(
                "restatement_excluded" if restated else "action_text"
            ),
        )
        goal.progress_log.append(entry)
        goal.progress_log = goal.progress_log[-200:]
        goal.updated_at = time.time()
        self._store.save(goal)

        logger.info(
            "[goal] progress id=%s valence=%+.2f success=%s artifacts+%d "
            "ran=%d questions-%d actions-%d withheld=%d evidence=%s",
            goal.id, valence, success, len(new_artifacts), len(artifacts_ran),
            len(addressed), len(actions_done), len(actions_withheld),
            entry.evidence_path,
        )
        if actions_withheld:
            logger.info(
                "[doing] tick=%d goal=%s %s described but did not run: %s",
                tick_number, goal.id, tool_name or "no tool",
                "; ".join(a[:80] for a in actions_withheld),
            )
        await self._log_event(
            "progress",
            goal=goal,
            reason="action_outcome",
            before=before_summary,
            data={
                "tick_number": tick_number,
                "entry": entry.model_dump(),
                "valence": valence,
                "recent_valence": goal.recent_valence(self._config.valence_window),
                "episode_ids": list(episode_ids or []),
                # Phase D provenance, hoisted out of the entry so a log reader
                # (and `prometheus analyze`) can count doing-vs-describing
                # without unpacking the progress entry.
                "tool_name": tool_name,
                "artifacts_run": artifacts_ran,
                "actions_withheld": actions_withheld,
                "evidence_path": entry.evidence_path,
            },
        )

        goal = await self._apply_lifecycle_criteria(goal, tick_number, episode_ids)
        if self._active_goal is not None and self._active_goal.id == goal.id:
            self._active_goal = goal if goal.status == GoalStatus.ACTIVE else None
        return goal

    async def _apply_lifecycle_criteria(
        self, goal: Goal, tick_number: int, episode_ids: list[str] | None,
    ) -> Goal:
        """Frustration-pause, abandonment, and completion checks."""
        cfg = self._config

        # Completion: everything the goal set out to resolve is resolved, and
        # at least one outcome actually succeeded. Lists only empty via the
        # addressed/done heuristics (or a spawn that filled them in).
        if (
            goal.status == GoalStatus.ACTIVE
            and not goal.open_questions
            and not goal.next_actions
            and any(v.success for v in goal.valence_history)
        ):
            return await self._change_status(
                goal, GoalStatus.COMPLETED,
                reason="all_questions_and_actions_resolved",
                tick_number=tick_number,
                episode_ids=episode_ids,
            )

        # Frustration: sustained negative valence takes the goal out of
        # rotation; too many pauses ends pursuit entirely.
        recent_entries = goal.valence_history[-cfg.valence_window:]
        if (
            goal.status == GoalStatus.ACTIVE
            and len(recent_entries) >= cfg.min_valence_entries_to_pause
            and goal.recent_valence(cfg.valence_window) <= cfg.pause_valence_threshold
        ):
            if goal.times_paused + 1 >= cfg.max_pauses_before_abandon:
                return await self._change_status(
                    goal, GoalStatus.ABANDONED,
                    reason="sustained_frustration_after_max_pauses",
                    tick_number=tick_number,
                    episode_ids=episode_ids,
                )
            goal.times_paused += 1
            goal.paused_at_tick = tick_number
            return await self._change_status(
                goal, GoalStatus.PAUSED,
                reason="sustained_negative_valence",
                tick_number=tick_number,
                episode_ids=episode_ids,
            )
        return goal

    # ── Lifecycle / review mode ───────────────────────────────────────────

    async def approve_goal(self, goal_id: str, tick_number: int = 0) -> Goal | None:
        """Approve a PENDING goal into ACTIVE (review mode)."""
        goal = self._store.get(goal_id)
        if goal is None or goal.status != GoalStatus.PENDING:
            return None
        return await self._change_status(
            goal, GoalStatus.ACTIVE, reason="approved_via_api",
            tick_number=tick_number,
        )

    async def reject_goal(self, goal_id: str, tick_number: int = 0) -> Goal | None:
        """Reject a PENDING goal into ABANDONED (review mode)."""
        goal = self._store.get(goal_id)
        if goal is None or goal.status != GoalStatus.PENDING:
            return None
        return await self._change_status(
            goal, GoalStatus.ABANDONED, reason="rejected_via_api",
            tick_number=tick_number,
        )

    async def _change_status(
        self,
        goal: Goal,
        new_status: str,
        reason: str,
        tick_number: int = 0,
        episode_ids: list[str] | None = None,
    ) -> Goal:
        """Transition a goal's status with a full before/after audit event."""
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid goal status: {new_status}")
        before_summary = goal.summary_dict()
        old_status = goal.status
        goal.status = new_status
        goal.updated_at = time.time()
        self._store.save(goal)

        if self._active_goal is not None and self._active_goal.id == goal.id:
            if new_status == GoalStatus.ACTIVE:
                self._active_goal = goal
            else:
                self._active_goal = None

        logger.info(
            "[goal] status id=%s title=%r %s -> %s reason=%s",
            goal.id, goal.title[:60], old_status, new_status, reason,
        )
        await self._log_event(
            "status_changed",
            goal=goal,
            reason=reason,
            before=before_summary,
            data={
                "tick_number": tick_number,
                "from_status": old_status,
                "to_status": new_status,
                "episode_ids": list(episode_ids or []),
                "recent_valence": goal.recent_valence(self._config.valence_window),
                "times_paused": goal.times_paused,
            },
        )
        return goal

    # ── Circuit breaker support ───────────────────────────────────────────

    def forced_action_args(
        self, tool_name: str, thought_text: str = "",
    ) -> dict[str, Any] | None:
        """Derive circuit-breaker args for a tool from the selected goal.

        The forced action becomes the selected goal's top next_action: if that
        action names this tool and carries args, they are used verbatim;
        otherwise args are derived from the goal's own content (top
        next_action, open questions, title, artifacts). With no goal, the
        current thought is the only honest source of intent — there is no
        hardcoded stand-in query anymore.

        Args:
            tool_name: The tool the breaker chose.
            thought_text: Current monologue, used when no goal is selected.

        Returns:
            Args dict, or None when no honest args can be derived (the caller
            should pick a different tool).
        """
        goal = self._active_goal
        top_action = goal.next_actions[0] if goal and goal.next_actions else None

        if top_action is not None and top_action.tool == tool_name and top_action.tool_args:
            return dict(top_action.tool_args)

        if tool_name == "web_search":
            source = ""
            if goal is not None:
                if top_action is not None:
                    source = top_action.description
                elif goal.open_questions:
                    source = goal.open_questions[0]
                else:
                    source = goal.title
            elif thought_text.strip():
                source = thought_text
            query = compress_query(source)
            return {"query": query} if query else None

        if tool_name == "shell":
            if goal is not None and goal.artifacts:
                return {"command": f"ls -la {goal.artifacts[0]}"}
            return {"command": "ls ~/projects || mkdir -p ~/projects && ls ~/projects"}

        if tool_name == "journal":
            if goal is not None:
                step = top_action.description if top_action else "decide the next concrete step"
                return {
                    "entry": (
                        f"Progress notes on '{goal.title}'. Next step: {step}"
                    ),
                }
            return {"entry": "Reflecting on what to do next."}

        if tool_name == "write_file":
            if goal is None:
                return None
            questions = "\n".join(f"- {q}" for q in goal.open_questions[:3])
            steps = "\n".join(f"- {a.description}" for a in goal.next_actions[:3])
            return {
                "path": f"writings/{int(time.time())}_goal_notes.md",
                "content": (
                    f"# {goal.title}\n\n{goal.description}\n\n"
                    + (f"## Open questions\n{questions}\n\n" if questions else "")
                    + (f"## Next steps\n{steps}\n" if steps else "")
                ),
            }

        if tool_name == "web_fetch":
            # A URL cannot be honestly invented; only explicit args qualify.
            return None

        if tool_name == "execute_code":
            return {"code": "import sys; print(f'Python {sys.version}')"}

        # Unknown tools: force with empty args, as the breaker always did —
        # argument validation downgrades cleanly if the tool needs params.
        return {}

    # ── Event plumbing ────────────────────────────────────────────────────

    async def _log_event(
        self,
        subtype: str,
        goal: Goal,
        reason: str,
        data: dict[str, Any] | None = None,
        before: dict[str, Any] | None = None,
    ) -> None:
        """Emit a goal event to the JSONL log and the event bus. Never raises."""
        after_summary = goal.summary_dict()
        try:
            if self._event_logger is not None:
                await self._event_logger.log_goal_event(
                    subtype,
                    goal_id=goal.id,
                    reason=reason,
                    data=data or {},
                    before=before,
                    after=after_summary,
                )
            if self._event_bus is not None:
                await self._event_bus.emit(f"goal.{subtype}", {
                    "goal_id": goal.id,
                    "title": goal.title,
                    "status": goal.status,
                    "reason": reason,
                })
        except Exception:
            logger.exception("[goal] failed to emit goal.%s event", subtype)
