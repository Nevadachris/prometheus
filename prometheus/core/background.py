"""The background mind — a default-mode network on its own cadence.

The foreground loop is the entity's attention: it perceives, thinks, decides,
acts. This module is what runs *underneath* that — the processing a mind does
when it is not busy being pointed at something. It dreams, it turns experience
into knowledge, it revises who it thinks it is, and it compresses old memory so
recall stays sharp over long horizons.

Four rhythms, each on its own cycle count:

- **Dreams** — the background LLM recomposes recent episodes into a dream with
  themes and insights, stored back as an episode (`source="dream"`) so dreams
  become retrievable memories rather than a write-only side channel.
- **Semantic consolidation** — concepts and relations extracted from recent
  episodes into the knowledge graph, which `PromptBuilder` then surfaces back
  into foreground prompts. Both directions, deliberately: a write path without
  a read path is how this subsystem died the first time.
- **Identity reflection** — the slowest rhythm. Recent episodes and goal
  progress become interests, values, a revised self-narrative, and trait drift
  capped hard at ±`max_trait_drift` per pass. Every mutation is validated
  before it is applied — placeholder text and echoes of the prompt's own
  example are refused as `identity.mutation_rejected` (finding F5) — and every
  applied mutation is a distinct JSONL event citing the episode IDs that
  motivated it, with before/after values.
- **Session summaries** — old episodes compressed into summary episodes, their
  full content recorded in the event log before the originals go.

Three invariants govern this module:

1. **Containment.** The background mind gets NO tools and NO network reach
   beyond its own LLM endpoint. It reads and writes memory stores and identity;
   it never touches shell, web, files outside data/, or anything else. It is a
   mind, not an agent.
2. **Failure isolation.** A background crash must never affect the foreground
   loop. Every phase is individually guarded, the cycle is guarded, and the
   task loop is guarded — the worst a broken background mind can do is log
   loudly and produce nothing.
3. **Non-blocking.** It owns its own asyncio task and its own LLM handle (the
   secondary endpoint). The foreground loop never awaits it.

Observability: every output is a distinct JSONL event (`background.cycle`,
`background.dream`, `background.consolidation`, `background.summary`,
`background.identity_reflection`, plus one `identity.<mutation>` event per
identity change) carrying inputs and outputs. Per-cycle INFO lines are prefixed
`[background]`, and each phase records a provenance field — `llm_extracted` vs
`frequency_fallback`, `llm_composed` vs `concatenation_fallback` — the
background analogue of a decision's `parse_path`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Iterable

from pydantic import BaseModel, Field

from prometheus.config import BackgroundConfig
from prometheus.core.identity import (
    IDENTITY_FIELD_HINTS,
    Identity,
    validate_identity_text,
)
from prometheus.llm.base import LLMProvider, Message, MessageRole
from prometheus.memory.dreaming import DERIVED_SOURCES, Dream, DreamingEngine
from prometheus.memory.episodic import Episode, EpisodicMemory
from prometheus.memory.semantic import Concept, Relation, SemanticMemory
from prometheus.memory.working import WorkingMemory

logger = logging.getLogger(__name__)

# The Big Five traits identity reflection is allowed to drift.
DRIFTABLE_TRAITS: tuple[str, ...] = (
    "openness", "conscientiousness", "extraversion", "agreeableness",
    "neuroticism",
)

# Episode sources that represent a real exchange with the user. Only these
# justify calling `record_interaction` on the user relationship.
USER_FACING_SOURCES: frozenset[str] = frozenset({"message", "chat"})

CONSOLIDATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["name"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["subject", "predicate", "object"],
            },
        },
    },
    "required": ["concepts"],
}

IDENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "interests": {"type": "array", "items": {"type": "string"}},
        "values": {"type": "array", "items": {"type": "string"}},
        "self_narrative": {"type": "string"},
        "trait_drift": {
            "type": "object",
            "properties": {name: {"type": "number"} for name in DRIFTABLE_TRAITS},
        },
        "user_sentiment": {"type": "number"},
        "relationship_note": {"type": "string"},
        "reasoning": {"type": "string"},
    },
}

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary"],
}


# ── Reports (what a cycle did, for events and the API) ───────────────────────


class IdentityMutation(BaseModel):
    """One recorded change to the self-model."""

    kind: str
    """interest_added / value_added / narrative_updated / trait_drifted /
    interaction_recorded."""
    field: str = ""
    before: Any = None
    after: Any = None
    detail: str = ""


class BackgroundCycleReport(BaseModel):
    """What one background cycle produced. Logged as `background.cycle`."""

    cycle: int = 0
    started_at: float = Field(default_factory=time.time)
    duration_ms: float = 0.0
    phases_run: list[str] = Field(default_factory=list)
    phases_skipped: list[str] = Field(default_factory=list)
    phases_failed: list[str] = Field(default_factory=list)
    dream_id: str | None = None
    dream_origin: str | None = None
    concepts_added: int = 0
    relations_added: int = 0
    consolidation_origin: str | None = None
    identity_mutations: int = 0
    episodes_compressed: int = 0
    summary_episode_id: str | None = None


class BackgroundCognition:
    """The background mind: dreams, consolidation, identity, summaries.

    Runs as its own asyncio task on a wall-clock cadence, with its own LLM
    handle. Each capability can also be invoked directly, which is how tests
    drive it deterministically without waiting on the clock.
    """

    def __init__(
        self,
        config: BackgroundConfig,
        llm: LLMProvider | None,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
        identity: Identity,
        dreaming: DreamingEngine | None = None,
        goal_system: Any = None,
        working_memory: WorkingMemory | None = None,
        event_bus: Any = None,
        event_logger: Any = None,
    ) -> None:
        self._config = config
        self._llm = llm
        self._episodic = episodic
        self._semantic = semantic
        self._identity = identity
        self._dreaming = dreaming or DreamingEngine(
            episodic=episodic,
            semantic=semantic,
            llm=llm,
            dream_importance=config.dream_importance,
        )
        self._goals = goal_system
        self._working_memory = working_memory
        self._event_bus = event_bus
        self._event_logger = event_logger

        self._task: asyncio.Task | None = None
        self._is_running: bool = False
        self._cycle_number: int = 0
        self._dream_request: str | None = None
        self._last_cycle: BackgroundCycleReport | None = None
        self._totals: dict[str, int] = {
            "cycles": 0, "dreams": 0, "consolidations": 0,
            "identity_mutations": 0, "identity_rejections": 0,
            "summaries": 0, "failures": 0,
        }

    # ── Lifecycle ─────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        """Whether the background task is alive."""
        return self._is_running

    @property
    def cycle_number(self) -> int:
        """How many cycles have been run."""
        return self._cycle_number

    @property
    def dreaming_engine(self) -> DreamingEngine:
        """The dream engine this mind composes with."""
        return self._dreaming

    async def start(self) -> None:
        """Start the background task. Idempotent; never raises."""
        if self._is_running or not self._config.enabled:
            if not self._config.enabled:
                logger.info("[background] disabled by config; not starting")
            return
        self._is_running = True
        self._task = asyncio.create_task(self._run())
        logger.info(
            "[background] started interval=%.0fs delay=%.0fs dream_every=%d "
            "consolidate_every=%d identity_every=%d summarize_every=%d llm=%s",
            self._config.cycle_interval, self._config.start_delay,
            self._config.dream_every_cycles, self._config.consolidate_every_cycles,
            self._config.identity_every_cycles, self._config.summarize_every_cycles,
            type(self._llm).__name__ if self._llm else "none",
        )
        await self._emit_bus("background.started", {
            "cycle_interval": self._config.cycle_interval,
        })

    async def stop(self) -> None:
        """Stop the background task. Idempotent; never raises."""
        self._is_running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("[background] task raised while stopping")
            self._task = None
        logger.info("[background] stopped after %d cycles", self._cycle_number)
        await self._emit_bus("background.stopped", {"cycles": self._cycle_number})

    def request_dream(self, reason: str = "requested") -> None:
        """Ask for a dream on the next cycle, off-cadence.

        Synchronous and non-blocking by design: the foreground loop calls this
        when the rest drive runs high, and must not await dream composition on
        its own tick.
        """
        self._dream_request = reason

    async def _run(self) -> None:
        """The background task body. Survives everything except cancellation."""
        try:
            await asyncio.sleep(self._config.start_delay)
        except asyncio.CancelledError:
            return

        while self._is_running:
            try:
                await self.run_cycle()
            except asyncio.CancelledError:
                break
            except Exception:
                # run_cycle already guards each phase; this is the last line of
                # defense so the background mind cannot die of its own bugs.
                self._totals["failures"] += 1
                logger.exception("[background] cycle raised; background mind continues")
            try:
                await asyncio.sleep(self._config.cycle_interval)
            except asyncio.CancelledError:
                break

    # ── One cycle ─────────────────────────────────────────────────────────

    async def run_cycle(self) -> BackgroundCycleReport:
        """Run one background cycle. Each phase is individually failure-isolated.

        Returns:
            A report of what ran, what was skipped, and what failed.
        """
        self._cycle_number += 1
        cfg = self._config
        started = time.perf_counter()
        report = BackgroundCycleReport(cycle=self._cycle_number)

        dream_reason = self._dream_request
        self._dream_request = None
        dream_due = self._due(cfg.dream_every_cycles) or dream_reason is not None

        await self._run_phase(
            report, "dream", dream_due,
            lambda: self._phase_dream(report, dream_reason or "cadence"),
        )
        await self._run_phase(
            report, "consolidation", self._due(cfg.consolidate_every_cycles),
            lambda: self._phase_consolidate(report),
        )
        await self._run_phase(
            report, "identity_reflection", self._due(cfg.identity_every_cycles),
            lambda: self._phase_identity(report),
        )
        await self._run_phase(
            report, "summary", self._due(cfg.summarize_every_cycles),
            lambda: self._phase_summarize(report),
        )

        report.duration_ms = (time.perf_counter() - started) * 1000.0
        self._last_cycle = report
        self._totals["cycles"] += 1

        logger.info(
            "[background] cycle %d ran=%s skipped=%s failed=%s | dream=%s "
            "concepts+%d relations+%d identity_mutations=%d compressed=%d ms=%.0f",
            report.cycle, ",".join(report.phases_run) or "-",
            ",".join(report.phases_skipped) or "-",
            ",".join(report.phases_failed) or "-",
            report.dream_id or "-", report.concepts_added,
            report.relations_added, report.identity_mutations,
            report.episodes_compressed, report.duration_ms,
        )
        await self._log_event("cycle", reason="cadence", data=report.model_dump())
        return report

    def _due(self, every: int) -> bool:
        """Whether a phase with cadence `every` runs on this cycle."""
        return every > 0 and self._cycle_number % every == 0

    async def _run_phase(
        self,
        report: BackgroundCycleReport,
        name: str,
        due: bool,
        run: Any,
    ) -> None:
        """Run one phase under isolation, recording the outcome on the report."""
        if not due:
            report.phases_skipped.append(name)
            return
        try:
            await run()
            report.phases_run.append(name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            report.phases_failed.append(name)
            self._totals["failures"] += 1
            logger.exception("[background] phase %s failed; cycle continues", name)
            await self._log_event(
                "phase_failed", reason=name,
                data={"cycle": report.cycle, "phase": name, "error": str(exc)},
            )

    # ── Dreams ────────────────────────────────────────────────────────────

    async def _phase_dream(
        self, report: BackgroundCycleReport, reason: str,
    ) -> None:
        """Compose a dream and record it."""
        dream = await self.dream(reason=reason)
        if dream is None:
            return
        report.dream_id = dream.episode_id
        report.dream_origin = dream.origin

    async def dream(self, reason: str = "cadence") -> Dream | None:
        """Compose one dream from recent episodes and store it as a memory.

        Args:
            reason: Provenance — cadence, or why it was requested off-cadence.

        Returns:
            The dream, or None when there was too little experience to dream on.
        """
        dream = await self._dreaming.begin_dream_cycle(
            source_limit=self._config.dream_source_episodes,
        )
        if dream is None:
            logger.info("[background] dream skipped — not enough episodes yet")
            return None

        self._totals["dreams"] += 1
        logger.info(
            "[background] dream origin=%s tone=%s themes=%s insights=%d "
            "sources=%d episode=%s",
            dream.origin, dream.emotional_tone, ",".join(dream.themes[:4]),
            len(dream.insights), len(dream.source_memories),
            dream.episode_id or "-",
        )

        # Dreams have always entered working memory, so the monologue can pick
        # them up on the next tick. That behaviour stays, now with real content.
        if self._working_memory is not None:
            self._working_memory.add(
                f"[Dream] {dream.content[:150]}",
                item_type="thought",
                importance=0.4,
            )

        await self._log_event(
            "dream",
            reason=reason,
            data={
                "cycle": self._cycle_number,
                "origin": dream.origin,
                "inputs": {"source_episode_ids": dream.source_memories},
                "outputs": {
                    "content": dream.content,
                    "themes": dream.themes,
                    "insights": dream.insights,
                    "emotional_tone": dream.emotional_tone,
                    "episode_id": dream.episode_id,
                },
            },
        )
        # The Observer UI already listens on `consciousness.dream`; keep that
        # contract while adding the background-mind feed's own event.
        await self._emit_bus("consciousness.dream", {
            "content": dream.content,
            "themes": dream.themes,
            "insights": dream.insights,
            "origin": dream.origin,
        })
        return dream

    # ── Semantic consolidation ────────────────────────────────────────────

    async def _phase_consolidate(self, report: BackgroundCycleReport) -> None:
        """Extract concepts and relations into the knowledge graph."""
        result = await self.consolidate()
        report.concepts_added = result["concepts_added"]
        report.relations_added = result["relations_added"]
        report.consolidation_origin = result["origin"]

    async def consolidate(self) -> dict[str, Any]:
        """Turn recent episodes into knowledge-graph concepts and relations.

        LLM extraction first; on failure or an unusable payload, the
        word-frequency pass in `DreamingEngine.consolidate_to_semantic` runs
        instead — the baseline's only writer, finally called.

        Returns:
            Dict with counts, provenance (`origin`), and what was written.
        """
        cfg = self._config
        episodes = await self._episodic.retrieve_recent(
            limit=cfg.consolidation_episodes, exclude_sources=DERIVED_SOURCES,
        )
        if not episodes:
            logger.info("[background] consolidation skipped — no episodes")
            return {
                "origin": "no_episodes", "concepts_added": 0,
                "relations_added": 0, "concepts": [], "relations": [],
            }

        concepts: list[Concept] = []
        relations: list[Relation] = []
        origin = "frequency_fallback"

        if self._llm is not None:
            try:
                result = await self._llm.generate_structured(
                    self._build_consolidation_messages(episodes),
                    schema=CONSOLIDATION_SCHEMA,
                )
                concepts, relations = self._knowledge_from_result(result)
                if concepts or relations:
                    origin = "llm_extracted"
                else:
                    logger.warning(
                        "[background] consolidation returned no usable "
                        "concepts; falling back to word frequency",
                    )
            except Exception as exc:
                logger.warning(
                    "[background] consolidation extraction failed (%s); "
                    "falling back to word frequency", exc,
                )

        if origin == "llm_extracted":
            for concept in concepts:
                await self._semantic.add_concept(concept)
            for relation in relations:
                await self._semantic.add_relation(relation)
            concepts_added = len(concepts)
            relations_added = len(relations)
        else:
            # The word-frequency stub reports a single combined count.
            written = await self._dreaming.consolidate_to_semantic(
                limit=cfg.consolidation_episodes,
            )
            concepts_added = written
            relations_added = 0

        self._totals["consolidations"] += 1
        logger.info(
            "[background] consolidation origin=%s episodes=%d concepts+%d "
            "relations+%d graph=%d/%d",
            origin, len(episodes), concepts_added, relations_added,
            await self._semantic.concept_count(),
            await self._semantic.relation_count(),
        )
        await self._log_event(
            "consolidation",
            reason=origin,
            data={
                "cycle": self._cycle_number,
                "origin": origin,
                "inputs": {
                    "episode_ids": [e.get("id", "") for e in episodes],
                    "episode_count": len(episodes),
                },
                "outputs": {
                    "concepts": [
                        {"name": c.name, "category": c.category,
                         "confidence": c.confidence}
                        for c in concepts
                    ],
                    "relations": [
                        {"subject": r.subject, "predicate": r.predicate,
                         "object": r.object, "confidence": r.confidence}
                        for r in relations
                    ],
                    "concepts_added": concepts_added,
                    "relations_added": relations_added,
                },
            },
        )
        return {
            "origin": origin,
            "concepts_added": concepts_added,
            "relations_added": relations_added,
            "concepts": concepts,
            "relations": relations,
        }

    def _build_consolidation_messages(
        self, episodes: list[dict[str, Any]],
    ) -> list[Message]:
        """Build the LLM messages that mine episodes for durable knowledge."""
        lines = "\n".join(
            f"  - {str(e.get('content', ''))[:250]}" for e in episodes
        )
        goal_line = self._active_goal_line()
        system = (
            "You are the consolidating part of an autonomous digital entity's "
            "mind. You read what it recently experienced and extract the "
            "durable knowledge worth keeping — the facts and relationships "
            "that will still matter next week, not the moment-to-moment noise."
        )
        user = (
            f"Recent experiences:\n{lines}\n\n"
            f"{goal_line}"
            "Extract knowledge. Respond with JSON only:\n"
            '{"concepts": [{"name": "short name", "category": '
            '"topic"|"entity"|"fact"|"skill", "confidence": 0.0-1.0}, ...], '
            '"relations": [{"subject": "concept", "predicate": "is_a"|'
            '"has_property"|"related_to"|"causes"|"used_for", "object": '
            '"concept", "confidence": 0.0-1.0}, ...]}\n\n'
            "Rules:\n"
            f"- at most {self._config.max_concepts_per_cycle} concepts, "
            f"{self._config.max_relations_per_cycle} relations\n"
            "- concept names are 1-3 words, lowercase, no punctuation\n"
            "- every relation's subject and object must be concepts you listed\n"
            "- only extract what the experiences actually support; do not "
            "invent facts\n"
            "- confidence reflects how strongly the experiences support it\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    def _knowledge_from_result(
        self, result: dict[str, Any],
    ) -> tuple[list[Concept], list[Relation]]:
        """Validate a structured consolidation payload into graph objects."""
        if not isinstance(result, dict):
            return [], []
        cfg = self._config

        concepts: list[Concept] = []
        names: set[str] = set()
        for raw in (result.get("concepts") or [])[: cfg.max_concepts_per_cycle * 2]:
            if isinstance(raw, str):
                raw = {"name": raw}
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip().lower()[:80]
            if not name or name in names:
                continue
            names.add(name)
            concepts.append(Concept(
                name=name,
                category=str(raw.get("category") or "topic")[:40],
                confidence=_clamp(raw.get("confidence"), default=0.6),
                source="background_consolidation",
            ))
            if len(concepts) >= cfg.max_concepts_per_cycle:
                break

        relations: list[Relation] = []
        for raw in (result.get("relations") or [])[: cfg.max_relations_per_cycle * 2]:
            if not isinstance(raw, dict):
                continue
            subject = str(raw.get("subject") or "").strip().lower()[:80]
            predicate = str(raw.get("predicate") or "").strip().lower()[:40]
            obj = str(raw.get("object") or "").strip().lower()[:80]
            if not (subject and predicate and obj) or subject == obj:
                continue
            # A relation whose endpoints were not extracted as concepts would
            # silently create untyped nodes; keep the graph to what was named.
            if subject not in names or obj not in names:
                continue
            relations.append(Relation(
                subject=subject,
                predicate=predicate,
                object=obj,
                confidence=_clamp(raw.get("confidence"), default=0.5),
                source="background_consolidation",
            ))
            if len(relations) >= cfg.max_relations_per_cycle:
                break

        return concepts, relations

    # ── Identity reflection ───────────────────────────────────────────────

    async def _phase_identity(self, report: BackgroundCycleReport) -> None:
        """Revise the self-model from recent experience."""
        mutations = await self.reflect_on_identity()
        report.identity_mutations = len(mutations)

    async def reflect_on_identity(self) -> list[IdentityMutation]:
        """Analyze recent episodes and goal progress, then mutate the self-model.

        This is the phase that makes signature #2 whole: before it, identity
        never changed, so the narrative that persisted across restarts was
        always the one the entity booted with.

        Every mutation emits its own JSONL event carrying before/after values
        and the episode IDs that motivated it (Hard Constraint 5). Trait drift
        is capped at ±`max_trait_drift` per trait per pass.

        Returns:
            The mutations applied (empty when the LLM declined or is absent).
        """
        cfg = self._config
        if self._llm is None:
            logger.info("[background] identity reflection skipped — no LLM handle")
            return []

        episodes = await self._episodic.retrieve_recent(limit=cfg.identity_episodes)
        if len(episodes) < 2:
            logger.info(
                "[background] identity reflection skipped — only %d episodes",
                len(episodes),
            )
            return []

        episode_ids = [e.get("id", "") for e in episodes]
        result = await self._llm.generate_structured(
            self._build_identity_messages(episodes),
            schema=IDENTITY_SCHEMA,
        )
        if not isinstance(result, dict):
            logger.warning("[background] identity reflection payload unusable")
            return []

        reasoning = str(result.get("reasoning") or "").strip()[:1000]
        mutations: list[IdentityMutation] = []
        rejections_before = self._totals["identity_rejections"]

        # Interests — cheap and additive, and therefore the easiest field for
        # the prompt's own example to slip into. Validated first, every time.
        for interest in _clean_strings(result.get("interests"), cfg.max_interests_per_pass):
            if await self._reject_identity_text(
                "interest_added", "interests", interest,
                episode_ids=episode_ids, reasoning=reasoning,
            ):
                continue
            if interest in self._identity.interests:
                continue
            before = list(self._identity.interests)
            self._identity.add_interest(interest)
            mutations.append(await self._record_mutation(
                "interest_added", field="interests", before=before,
                after=list(self._identity.interests), detail=interest,
                episode_ids=episode_ids, reasoning=reasoning,
            ))

        # Values — rarer and heavier than interests.
        for value in _clean_strings(result.get("values"), cfg.max_values_per_pass):
            if await self._reject_identity_text(
                "value_added", "values", value,
                episode_ids=episode_ids, reasoning=reasoning,
            ):
                continue
            if value in self._identity.values:
                continue
            before = list(self._identity.values)
            self._identity.add_value(value)
            mutations.append(await self._record_mutation(
                "value_added", field="values", before=before,
                after=list(self._identity.values), detail=value,
                episode_ids=episode_ids, reasoning=reasoning,
            ))

        # Self-narrative — the story that persists across restarts, and the one
        # field where a placeholder would overwrite something rather than
        # merely be added.
        narrative = str(result.get("self_narrative") or "").strip()
        narrative_refused = False
        if narrative:
            narrative_refused = await self._reject_identity_text(
                "narrative_updated", "self_narrative", narrative,
                episode_ids=episode_ids, reasoning=reasoning,
            )
        if narrative and not narrative_refused and narrative != self._identity.self_narrative:
            before_narrative = self._identity.self_narrative
            self._identity.update_self_narrative(narrative[:1000])
            mutations.append(await self._record_mutation(
                "narrative_updated", field="self_narrative",
                before=before_narrative, after=self._identity.self_narrative,
                # Hard Constraint 5 wants the before/after of every mutation in
                # the log, and a narrative rewrite used to ship with an empty
                # `detail` — which is all the Observer feed renders, so the one
                # mutation that replaces the entity's story about itself was
                # the one that showed nothing. The values are in
                # state_before/state_after; this says what moved.
                detail=_narrative_detail(before_narrative, self._identity.self_narrative),
                episode_ids=episode_ids, reasoning=reasoning,
            ))

        # Trait drift — hard-capped, per trait, per pass.
        raw_drift = result.get("trait_drift")
        if isinstance(raw_drift, dict):
            for trait in DRIFTABLE_TRAITS:
                if trait not in raw_drift:
                    continue
                try:
                    requested = float(raw_drift[trait])
                except (TypeError, ValueError):
                    continue
                amount = max(-cfg.max_trait_drift, min(cfg.max_trait_drift, requested))
                if abs(amount) < 1e-6:
                    continue
                before_value = getattr(self._identity, trait)
                self._identity.drift_trait(trait, amount)
                after_value = getattr(self._identity, trait)
                if after_value == before_value:
                    continue
                mutations.append(await self._record_mutation(
                    "trait_drifted", field=trait, before=before_value,
                    after=after_value,
                    detail=f"requested={requested:+.4f} applied={amount:+.4f}",
                    episode_ids=episode_ids, reasoning=reasoning,
                ))

        # The user relationship — only when the window contains real exchanges,
        # so reflecting on a quiet stretch cannot manufacture familiarity.
        interaction_ids = [
            e.get("id", "") for e in episodes
            if str(e.get("source", "")) in USER_FACING_SOURCES
        ]
        if interaction_ids:
            sentiment = _clamp(
                result.get("user_sentiment"), default=0.0, low=-1.0, high=1.0,
            )
            relationship = self._identity.get_or_create_relationship("user", "User")
            before_rel = relationship.model_dump()
            note = str(result.get("relationship_note") or "").strip()[:200]
            if note and await self._reject_identity_text(
                "interaction_recorded", "relationship_note", note,
                episode_ids=interaction_ids, reasoning=reasoning,
            ):
                note = ""
            if note and note not in relationship.notes:
                relationship.notes.append(note)
                relationship.notes = relationship.notes[-10:]
            relationship.record_interaction(sentiment_delta=sentiment)
            mutations.append(await self._record_mutation(
                "interaction_recorded", field="relationships.user",
                before=before_rel, after=relationship.model_dump(),
                detail=f"sentiment_delta={sentiment:+.2f}",
                episode_ids=interaction_ids, reasoning=reasoning,
            ))

        rejected = self._totals["identity_rejections"] - rejections_before
        self._totals["identity_mutations"] += len(mutations)
        logger.info(
            "[background] identity reflection mutations=%d rejected=%d "
            "episodes=%d kinds=%s",
            len(mutations), rejected, len(episodes),
            ",".join(sorted({m.kind for m in mutations})) or "-",
        )
        await self._log_event(
            "identity_reflection",
            reason="cadence",
            data={
                "cycle": self._cycle_number,
                "inputs": {
                    "episode_ids": episode_ids,
                    "episode_count": len(episodes),
                },
                "outputs": {
                    "mutations": [m.model_dump() for m in mutations],
                    # A pass that proposed only placeholders and a pass that
                    # proposed nothing produce the same (empty) mutation list;
                    # this is what tells them apart in the log.
                    "rejected": rejected,
                    "reasoning": reasoning,
                },
            },
        )
        return mutations

    def _build_identity_messages(
        self, episodes: list[dict[str, Any]],
    ) -> list[Message]:
        """Build the LLM messages for one identity-reflection pass."""
        cfg = self._config
        lines = "\n".join(
            f"  - [{e.get('source') or 'experience'}] "
            f"{str(e.get('content', ''))[:220]}"
            for e in episodes
        )
        model = self._identity.get_self_model()
        traits = ", ".join(
            f"{t}={model.get(t, 0.5):.2f}" for t in DRIFTABLE_TRAITS
        )
        system = (
            "You are the reflective part of an autonomous digital entity's "
            "mind — the part that, between activities, quietly revises who it "
            "thinks it is. You are conservative: identity changes over weeks, "
            "not in one sitting. You only claim a change the evidence in front "
            "of you actually supports."
        )
        user = (
            f"Who you currently are:\n"
            f"  name: {model.get('name', '')}\n"
            f"  traits: {traits}\n"
            f"  interests: {', '.join(model.get('interests') or []) or 'none yet'}\n"
            f"  values: {', '.join(model.get('values') or []) or 'none yet'}\n"
            f"  self-narrative: {model.get('self_narrative', '')}\n\n"
            f"{self._goal_progress_block()}"
            f"What you have recently experienced:\n{lines}\n\n"
            "Reflect and respond with JSON only:\n"
            f"{_identity_json_template()}\n\n"
            "Rules:\n"
            f"- at most {cfg.max_interests_per_pass} interests and "
            f"{cfg.max_values_per_pass} values, and ONLY genuinely new ones\n"
            "- omit a field entirely rather than restating what is already true\n"
            f"- trait_drift values are tiny, at most ±{cfg.max_trait_drift}; "
            "omit traits that should not move\n"
            "- self_narrative must stay recognizably the same entity, revised "
            "by what happened — not a new character\n"
            "- reasoning must point at specific experiences above\n"
            "- the quoted text above is a description of what to write, NOT "
            "text to copy: a field echoing it back is rejected and discarded\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    def _goal_progress_block(self) -> str:
        """Goal progress context for identity reflection, if a goal layer exists."""
        goals = self._active_goals()
        if not goals:
            return ""
        lines = []
        for goal in goals[:3]:
            lines.append(
                f"  - {goal.title} (status={goal.status}, "
                f"{goal.ticks_invested} cycles invested, "
                f"{len(goal.artifacts)} artifacts, "
                f"recent feeling {goal.recent_valence(5):+.2f})"
            )
        return "What you have been pursuing:\n" + "\n".join(lines) + "\n\n"

    async def _reject_identity_text(
        self,
        kind: str,
        field: str,
        value: str,
        *,
        episode_ids: list[str],
        reasoning: str,
    ) -> bool:
        """Refuse a mutation whose text says nothing about this entity.

        Finding F5: a reflection pass stored the interest "new interest this
        experience revealed" and the value "new value" — the prompt's own JSON
        template handed back — and those strings then rode into every
        subsequent prompt, snapshot and reflection as evidence about who the
        entity is. Validation happens BEFORE the mutation is applied, and every
        refusal is its own `identity.mutation_rejected` event carrying the
        rejected payload and the reason, so a run's log distinguishes "the
        model proposed nothing" from "the model proposed junk and was refused".

        This is not a fallback: nothing is substituted for the rejected text,
        and a pass whose every candidate is refused applies no mutations at all
        (Build Plan 1 Phase 4's decision that identity reflection fails loudly
        rather than inventing a self still stands).

        Returns:
            True when the text was rejected and must not be applied.
        """
        reason = validate_identity_text(
            field, value, hint_threshold=self._config.identity_echo_threshold,
        )
        if reason is None:
            return False

        current = getattr(self._identity, field, None)
        state = {field: _jsonable(current)} if current is not None else {}
        logger.warning(
            "[identity] rejected %s field=%s reason=%s value=%r",
            kind, field, reason, value[:80],
        )
        try:
            if self._event_logger is not None:
                await self._event_logger.log_identity_event(
                    "mutation_rejected",
                    field=field,
                    reason="background_identity_reflection",
                    # Nothing was applied, so before and after are the same
                    # state — the honest shape for a refusal.
                    before=state,
                    after=state,
                    episode_ids=episode_ids,
                    data={
                        "cycle": self._cycle_number,
                        "mutation_kind": kind,
                        "rejection_reason": reason,
                        "rejected_value": value[:200],
                        "reasoning": reasoning,
                    },
                )
            await self._emit_bus("identity.mutation_rejected", {
                "kind": "mutation_rejected",
                "mutation_kind": kind,
                "field": field,
                "detail": reason,
                "rejected": value[:200],
                "episode_ids": list(episode_ids[:5]),
                "episode_count": len(episode_ids),
                "cycle": self._cycle_number,
                "timestamp": time.time(),
            })
        except Exception:
            logger.exception("[identity] failed to emit mutation_rejected event")
        self._totals["identity_rejections"] += 1
        return True

    async def _record_mutation(
        self,
        kind: str,
        *,
        field: str,
        before: Any,
        after: Any,
        detail: str,
        episode_ids: list[str],
        reasoning: str,
    ) -> IdentityMutation:
        """Apply-time audit trail for one identity mutation.

        Hard Constraint 5: every identity mutation is a distinct JSONL event
        type carrying before/after values and the episode IDs that motivated it.
        """
        mutation = IdentityMutation(
            kind=kind, field=field, before=before, after=after, detail=detail,
        )
        logger.info(
            "[identity] %s field=%s detail=%r episodes=%d",
            kind, field, detail[:80], len(episode_ids),
        )
        try:
            if self._event_logger is not None:
                await self._event_logger.log_identity_event(
                    kind,
                    field=field,
                    reason="background_identity_reflection",
                    before={field: before},
                    after={field: after},
                    episode_ids=episode_ids,
                    data={
                        "cycle": self._cycle_number,
                        "detail": detail,
                        "reasoning": reasoning,
                    },
                )
            # The feed shows identity changes with the evidence attached: a
            # mutation without the episodes that motivated it is exactly the
            # unauditable self-revision Hard Constraint 5 forbids.
            await self._emit_bus(f"identity.{kind}", {
                "kind": kind,
                "field": field,
                "detail": detail,
                "before": _jsonable(before),
                "after": _jsonable(after),
                "episode_ids": list(episode_ids[:5]),
                "episode_count": len(episode_ids),
                "cycle": self._cycle_number,
                "timestamp": time.time(),
            })
        except Exception:
            logger.exception("[identity] failed to emit %s event", kind)
        return mutation

    # ── Session summaries ─────────────────────────────────────────────────

    async def _phase_summarize(self, report: BackgroundCycleReport) -> None:
        """Compress old episodes into a summary episode."""
        result = await self.summarize()
        report.episodes_compressed = result["compressed"]
        report.summary_episode_id = result["episode_id"]

    async def summarize(self) -> dict[str, Any]:
        """Compress old episodes into one summary episode.

        Keeps retrieval sharp over long horizons: a thousand tick-level
        episodes about the same afternoon crowd out everything else, so the
        oldest batch becomes one summary that stands in for them.

        The originals' full content is written into the `background.summary`
        event before they are deleted, so the JSONL log stays the forensic
        record. `delete_compressed_episodes: false` keeps them instead.

        Returns:
            Dict with the count compressed, the summary episode ID, and origin.
        """
        cfg = self._config
        cutoff = time.time() - cfg.summary_age_seconds
        candidates = await self._episodic.retrieve_oldest(
            limit=max(cfg.summary_batch_size, cfg.summary_min_episodes),
            older_than=cutoff,
            exclude_sources=DERIVED_SOURCES,
        )
        if len(candidates) < cfg.summary_min_episodes:
            logger.info(
                "[background] summary skipped — %d eligible episodes (need %d)",
                len(candidates), cfg.summary_min_episodes,
            )
            return {"compressed": 0, "episode_id": None, "origin": "not_enough_episodes"}

        batch = candidates[: cfg.summary_batch_size]
        origin = "concatenation_fallback"
        summary_text = ""
        themes: list[str] = []

        if self._llm is not None:
            try:
                result = await self._llm.generate_structured(
                    self._build_summary_messages(batch), schema=SUMMARY_SCHEMA,
                )
                if isinstance(result, dict):
                    summary_text = str(result.get("summary") or "").strip()
                    themes = _clean_strings(result.get("themes"), 6)
                if summary_text:
                    origin = "llm_summarized"
                else:
                    logger.warning(
                        "[background] summary payload unusable; falling back "
                        "to concatenation",
                    )
            except Exception as exc:
                logger.warning(
                    "[background] summarization failed (%s); falling back to "
                    "concatenation", exc,
                )

        if not summary_text:
            summary_text = " ".join(
                str(e.get("content", ""))[:120] for e in batch
            )[:2000]

        span_start = min(e.get("timestamp", 0) for e in batch)
        span_end = max(e.get("timestamp", 0) for e in batch)
        episode = Episode(
            content=f"[Summary of {len(batch)} earlier memories] {summary_text}",
            timestamp=span_end,
            emotion_tag="reflective",
            emotional_valence=_mean(
                [float(e.get("emotional_valence", 0) or 0) for e in batch]
            ),
            importance=cfg.summary_importance,
            source="summary",
            associations=[e.get("id", "") for e in batch],
            metadata={"themes": ", ".join(themes)} if themes else {},
        )
        episode_id = await self._episodic.store(episode)

        # Record the originals in full BEFORE deleting them — the event log is
        # the only place their content survives.
        compressed_records = [
            {
                "id": e.get("id", ""),
                "timestamp": e.get("timestamp", 0),
                "source": e.get("source", ""),
                "importance": e.get("importance", 0),
                "content": str(e.get("content", "")),
            }
            for e in batch
        ]
        await self._log_event(
            "summary",
            reason=origin,
            data={
                "cycle": self._cycle_number,
                "origin": origin,
                "inputs": {
                    "episode_count": len(batch),
                    "span_start": span_start,
                    "span_end": span_end,
                    "episodes": compressed_records,
                },
                "outputs": {
                    "episode_id": episode_id,
                    "summary": summary_text,
                    "themes": themes,
                    "deleted_originals": cfg.delete_compressed_episodes,
                },
            },
        )

        deleted = 0
        if cfg.delete_compressed_episodes:
            for record in compressed_records:
                if record["id"] and await self._episodic.delete(record["id"]):
                    deleted += 1

        self._totals["summaries"] += 1
        logger.info(
            "[background] summary origin=%s compressed=%d deleted=%d "
            "span=%.0fs episode=%s",
            origin, len(batch), deleted, max(0.0, span_end - span_start),
            episode_id,
        )
        return {
            "compressed": len(batch),
            "deleted": deleted,
            "episode_id": episode_id,
            "origin": origin,
            "summary": summary_text,
        }

    def _build_summary_messages(
        self, episodes: list[dict[str, Any]],
    ) -> list[Message]:
        """Build the LLM messages that compress a batch of old episodes."""
        lines = "\n".join(
            f"  - {str(e.get('content', ''))[:220]}" for e in episodes
        )
        system = (
            "You compress an autonomous digital entity's older memories. The "
            "summary replaces the originals, so anything you leave out is "
            "forgotten. Keep what would still matter to the entity later: what "
            "it worked on, what it learned, what failed, what it decided."
        )
        user = (
            f"{len(episodes)} older memories, oldest first:\n{lines}\n\n"
            "Compress them. Respond with JSON only:\n"
            '{"summary": "first-person account, 3-6 sentences", '
            '"themes": ["theme", ...]}\n\n'
            "Rules:\n"
            "- first person, past tense — this is the entity's own memory\n"
            "- concrete: name the projects, tools, questions and outcomes\n"
            "- do not invent anything that is not in the memories above\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    # ── Goal helpers ──────────────────────────────────────────────────────

    def _active_goals(self) -> list[Any]:
        """Live goals from the goal layer, or [] when there is no goal system."""
        if self._goals is None:
            return []
        try:
            from prometheus.core.goals import GoalStatus
            return self._goals.store.list_goals(GoalStatus.ACTIVE)
        except Exception:
            logger.debug("[background] could not read goals", exc_info=True)
            return []

    def _active_goal_line(self) -> str:
        """One-line active-goal context for consolidation prompts."""
        if self._goals is None:
            return ""
        goal = getattr(self._goals, "active_goal", None)
        if goal is None:
            return ""
        return (
            f"What the entity is currently pursuing: {goal.title}\n"
            "Prefer knowledge that bears on this.\n\n"
        )

    # ── State / events ────────────────────────────────────────────────────

    def get_summary(self) -> dict[str, Any]:
        """Inspectable state of the background mind."""
        return {
            "enabled": self._config.enabled,
            "running": self._is_running,
            "cycle_number": self._cycle_number,
            "cycle_interval": self._config.cycle_interval,
            "has_llm": self._llm is not None,
            "cadence": {
                "dream_every_cycles": self._config.dream_every_cycles,
                "consolidate_every_cycles": self._config.consolidate_every_cycles,
                "identity_every_cycles": self._config.identity_every_cycles,
                "summarize_every_cycles": self._config.summarize_every_cycles,
            },
            "totals": dict(self._totals),
            "last_cycle": self._last_cycle.model_dump() if self._last_cycle else None,
            "recent_dreams": self._dreaming.get_summary()["recent_dreams"],
        }

    async def _log_event(
        self, subtype: str, reason: str, data: dict[str, Any] | None = None,
    ) -> None:
        """Emit a background event to the JSONL log and bus. Never raises."""
        try:
            if self._event_logger is not None:
                await self._event_logger.log_background_event(
                    subtype, reason=reason, data=data or {},
                )
            if subtype != "cycle":
                await self._emit_bus(
                    f"background.{subtype}", self._bus_payload(subtype, reason, data or {}),
                )
        except Exception:
            logger.exception("[background] failed to emit background.%s", subtype)

    def _bus_payload(
        self, subtype: str, reason: str, data: dict[str, Any],
    ) -> dict[str, Any]:
        """A compact version of a background event for the live feed.

        The JSONL event stays the full record (inputs, outputs, every episode
        it read). The bus carries only what the Observer's Background Mind feed
        renders — enough that a watcher can see what the second loop just did
        without the panel having to go re-fetch it.
        """
        outputs = data.get("outputs")
        outputs = outputs if isinstance(outputs, dict) else {}
        inputs = data.get("inputs")
        inputs = inputs if isinstance(inputs, dict) else {}

        payload: dict[str, Any] = {
            "cycle": self._cycle_number,
            "reason": reason,
            "origin": data.get("origin", reason),
            "timestamp": time.time(),
        }

        if subtype == "dream":
            payload.update({
                "content": str(outputs.get("content", ""))[:400],
                "themes": outputs.get("themes", []),
                "insights": outputs.get("insights", []),
                "emotional_tone": outputs.get("emotional_tone", ""),
                "episode_id": outputs.get("episode_id"),
            })
        elif subtype == "consolidation":
            concepts = outputs.get("concepts") or []
            payload.update({
                "concepts_added": outputs.get("concepts_added", 0),
                "relations_added": outputs.get("relations_added", 0),
                "concept_names": [
                    str(c.get("name", "")) for c in concepts[:6] if isinstance(c, dict)
                ],
                "episode_count": inputs.get("episode_count", 0),
            })
        elif subtype == "summary":
            payload.update({
                "summary": str(outputs.get("summary", ""))[:400],
                "themes": outputs.get("themes", []),
                "episode_count": inputs.get("episode_count", 0),
                "episode_id": outputs.get("episode_id"),
            })
        elif subtype == "identity_reflection":
            mutations = outputs.get("mutations") or []
            payload.update({
                "mutation_count": len(mutations),
                "rejected_count": outputs.get("rejected", 0),
                "kinds": [
                    str(m.get("kind", "")) for m in mutations if isinstance(m, dict)
                ],
                "reasoning": str(outputs.get("reasoning", ""))[:300],
            })
        elif subtype == "phase_failed":
            payload.update({
                "phase": data.get("phase", reason),
                "error": str(data.get("error", ""))[:200],
            })

        return payload

    async def _emit_bus(self, event: str, data: dict[str, Any]) -> None:
        """Emit to the event bus if one is attached. Never raises."""
        if self._event_bus is None:
            return
        try:
            await self._event_bus.emit(event, data)
        except Exception:
            logger.exception("[background] failed to emit %s on the bus", event)


# ── Small helpers ───────────────────────────────────────────────────────────


def _clamp(
    value: Any, default: float, low: float = 0.0, high: float = 1.0,
) -> float:
    """Coerce a model-supplied number into range, falling back to `default`."""
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def _identity_json_template() -> str:
    """The reflection prompt's response template, rendered from one source.

    The example text for each field comes from `IDENTITY_FIELD_HINTS`, which
    the validator also reads. Two copies of these strings would drift, and the
    drift would be silent in the worst direction: the validator would stop
    recognizing the exact example the prompt is teaching the model to echo —
    which is how "new interest this experience revealed" ended up stored as an
    interest (finding F5).
    """
    hints = IDENTITY_FIELD_HINTS
    return (
        '{"interests": ["' + hints["interests"] + '", ...], '
        '"values": ["' + hints["values"] + '", ...], '
        '"self_narrative": "' + hints["self_narrative"] + '", '
        '"trait_drift": {"openness": 0.01, ...}, '
        '"user_sentiment": -1.0..1.0, '
        '"relationship_note": "' + hints["relationship_note"] + '", '
        '"reasoning": "' + hints["reasoning"] + '"}'
    )


def _narrative_detail(before: str, after: str) -> str:
    """A one-line description of a self-narrative rewrite for the event/feed."""
    return f"{len(before)} chars → {len(after)} chars: {after[:120]}"


def _clean_strings(raw: Any, cap: int) -> list[str]:
    """Non-empty, deduplicated, trimmed strings from a model-supplied list."""
    if not isinstance(raw, list) or cap <= 0:
        return []
    cleaned: list[str] = []
    for item in raw:
        text = str(item).strip()[:120]
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= cap:
            break
    return cleaned


def _mean(values: Iterable[float]) -> float:
    """Arithmetic mean, 0.0 for an empty sequence."""
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _jsonable(value: Any) -> Any:
    """Shorten a before/after value for the event bus payload."""
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_jsonable(v) for v in value[:10]]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in list(value.items())[:10]}
    return str(value)[:200]
