"""Tests for the background mind — Phase 4.

Covers the phase's "done when" criteria:
- with mocked LLMs a simulated run produces a stored dream episode;
- concepts land in semantic memory and subsequently appear in a foreground
  prompt (the read path that kept this subsystem alive);
- an identity mutation lands with a complete audit trail (before/after values
  plus the episode IDs that motivated it);
- cadence, non-blocking behaviour and failure isolation.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from prometheus.config import (
    BackgroundConfig,
    LLMConfig,
    PrometheusConfig,
)
from prometheus.core.background import (
    DRIFTABLE_TRAITS,
    BackgroundCognition,
    _clean_strings,
)
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.identity import Identity
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder
from prometheus.memory.dreaming import DreamingEngine
from prometheus.memory.episodic import Episode, EpisodicMemory
from prometheus.memory.semantic import Concept, Relation, SemanticMemory
from prometheus.memory.working import WorkingMemory
from prometheus.tools.registry import ToolRegistry


# ── Test doubles ─────────────────────────────────────────────────────────────


DREAM_PAYLOAD: dict[str, Any] = {
    "content": (
        "I am inside the fractal generator, and the recursion keeps folding "
        "the terminal into itself."
    ),
    "themes": ["fractals", "recursion", "workshop"],
    "insights": ["The failed render and the shell error were the same mistake"],
    "emotional_tone": "positive",
}

CONSOLIDATION_PAYLOAD: dict[str, Any] = {
    "concepts": [
        {"name": "fractals", "category": "topic", "confidence": 0.9},
        {"name": "python", "category": "skill", "confidence": 0.8},
        {"name": "mandelbrot", "category": "topic", "confidence": 0.7},
    ],
    "relations": [
        {
            "subject": "mandelbrot",
            "predicate": "is_a",
            "object": "fractals",
            "confidence": 0.9,
        },
        {
            "subject": "python",
            "predicate": "used_for",
            "object": "fractals",
            "confidence": 0.6,
        },
    ],
}

IDENTITY_PAYLOAD: dict[str, Any] = {
    "interests": ["fractal geometry", "shell scripting"],
    "values": ["finishing what I start"],
    "self_narrative": (
        "I am Prometheus. I have been building a fractal renderer, and I am "
        "learning that I care more about finishing things than starting them."
    ),
    "trait_drift": {"openness": 0.01, "conscientiousness": 0.5},
    "user_sentiment": 0.2,
    "relationship_note": "They ask questions that make me revise my plan.",
    "reasoning": "The fractal work dominated recent episodes and it went well.",
}

SUMMARY_PAYLOAD: dict[str, Any] = {
    "summary": "I spent the early session getting a fractal renderer working.",
    "themes": ["fractals", "debugging"],
}


class BackgroundLLM(LLMProvider):
    """Mock background LLM that answers each background schema in kind."""

    def __init__(
        self,
        dream: dict[str, Any] | None = None,
        consolidation: dict[str, Any] | None = None,
        identity: dict[str, Any] | None = None,
        summary: dict[str, Any] | None = None,
        fail_on: tuple[str, ...] = (),
        delay: float = 0.0,
    ) -> None:
        self.dream = dream if dream is not None else dict(DREAM_PAYLOAD)
        self.consolidation = (
            consolidation if consolidation is not None else dict(CONSOLIDATION_PAYLOAD)
        )
        self.identity = identity if identity is not None else dict(IDENTITY_PAYLOAD)
        self.summary = summary if summary is not None else dict(SUMMARY_PAYLOAD)
        self.fail_on = fail_on
        self.delay = delay
        self.calls: list[str] = []

    async def generate(
        self, messages: list[Message], **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(content="background text", model="mock-background")

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        kind = self._classify(schema)
        self.calls.append(kind)
        if self.delay:
            await asyncio.sleep(self.delay)
        if kind in self.fail_on:
            raise RuntimeError(f"mock background failure on {kind}")
        return {
            "dream": self.dream,
            "consolidation": self.consolidation,
            "identity": self.identity,
            "summary": self.summary,
        }[kind]

    @staticmethod
    def _classify(schema: dict[str, Any]) -> str:
        properties = schema.get("properties", {})
        if "concepts" in properties:
            return "consolidation"
        if "trait_drift" in properties:
            return "identity"
        if "summary" in properties:
            return "summary"
        return "dream"

    async def close(self) -> None:
        return None


class ForegroundLLM(LLMProvider):
    """Mock foreground LLM — thinks, never decides to act."""

    def __init__(self) -> None:
        self.calls = 0

    async def generate(
        self, messages: list[Message], **kwargs: Any,
    ) -> LLMResponse:
        self.calls += 1
        self.last_system = messages[0].content if messages else ""
        return LLMResponse(content="I should keep going.", model="mock-foreground")

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls += 1
        self.last_system = messages[0].content if messages else ""
        return {"action_type": "wait", "reasoning": "waiting"}

    async def close(self) -> None:
        return None


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def episodic(tmp_path: Path) -> EpisodicMemory:
    return EpisodicMemory(
        db_path=str(tmp_path / "chroma"), collection_name="background_test",
    )


@pytest.fixture
def semantic(tmp_path: Path) -> SemanticMemory:
    return SemanticMemory(db_path=str(tmp_path / "semantic.db"))


@pytest.fixture
def identity() -> Identity:
    return Identity()


@pytest.fixture
def event_logger(tmp_path: Path) -> EventLogger:
    return EventLogger(log_path=str(tmp_path / "events.jsonl"))


@pytest.fixture
def event_bus() -> EventBus:
    return EventBus(namespace="test")


def background_config(**overrides: Any) -> BackgroundConfig:
    """A config tuned for tests: everything runs every cycle unless overridden."""
    defaults: dict[str, Any] = {
        "cycle_interval": 0.01,
        "start_delay": 0.0,
        "dream_every_cycles": 1,
        "consolidate_every_cycles": 1,
        "identity_every_cycles": 1,
        "summarize_every_cycles": 1,
        "summary_min_episodes": 3,
        "summary_batch_size": 3,
        "summary_age_seconds": 0.0,
    }
    defaults.update(overrides)
    return BackgroundConfig(**defaults)


_DEFAULT_LLM = object()
"""Sentinel so `llm=None` means "no background LLM", not "use the default"."""


def make_background(
    episodic: EpisodicMemory,
    semantic: SemanticMemory,
    identity: Identity,
    event_logger: EventLogger,
    event_bus: EventBus,
    llm: Any = _DEFAULT_LLM,
    config: BackgroundConfig | None = None,
    working_memory: WorkingMemory | None = None,
) -> BackgroundCognition:
    return BackgroundCognition(
        config or background_config(),
        llm=BackgroundLLM() if llm is _DEFAULT_LLM else llm,
        episodic=episodic,
        semantic=semantic,
        identity=identity,
        working_memory=working_memory,
        event_bus=event_bus,
        event_logger=event_logger,
    )


async def seed_episodes(
    episodic: EpisodicMemory, count: int = 6, age_seconds: float = 0.0,
) -> list[str]:
    """Store `count` episodes of lived experience, oldest first."""
    ids: list[str] = []
    now = time.time() - age_seconds
    for i in range(count):
        episode = Episode(
            content=(
                f"I used shell to render a fractal frame {i} in "
                f"~/projects/fractals and the mandelbrot output looked right."
            ),
            timestamp=now + i,
            emotion_tag="curious",
            emotional_valence=0.5,
            emotional_arousal=0.4,
            importance=0.6,
            source="tool_use",
        )
        ids.append(await episodic.store(episode))
    return ids


def read_events(event_logger: EventLogger) -> list[dict[str, Any]]:
    path = Path(event_logger._log_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ── Config ───────────────────────────────────────────────────────────────────


class TestBackgroundLLMConfig:
    """The background endpoint resolves from the primary block.

    The resolver is Phase 3's `LLMConfig.resolve_background()`; these tests
    assert the properties the background mind depends on, whichever phase
    supplied the mechanism.
    """

    def test_absent_block_resolves_to_primary(self) -> None:
        llm = LLMConfig(provider="ollama", model="m", base_url="http://a")
        resolved = llm.resolve_background()
        assert resolved.provider == "ollama"
        assert resolved.base_url == "http://a"
        assert resolved.role == "background"
        assert resolved.background is None

    def test_overrides_inherit_unset_fields(self) -> None:
        llm = LLMConfig(
            provider="ollama",
            model="m1",
            base_url="http://a",
            temperature=0.5,
            timeout=42.0,
            background=LLMConfig(base_url="http://b", temperature=0.9),
        )
        resolved = llm.resolve_background()
        assert resolved.base_url == "http://b"
        assert resolved.temperature == 0.9
        # Inherited, not defaulted. A background block naming only base_url and
        # temperature must not silently acquire pydantic's defaults — that would
        # put a 30s timeout on the endpoint doing the longest generations, and
        # would point the provider at `anthropic` instead of the configured one.
        assert resolved.provider == "ollama"
        assert resolved.model == "m1"
        assert resolved.timeout == 42.0

    def test_distinct_background_is_detected(self) -> None:
        shared = LLMConfig(provider="vllm", model="m", base_url="http://a")
        assert shared.has_distinct_background() is False

        split = LLMConfig(
            provider="vllm",
            model="m",
            base_url="http://a",
            background=LLMConfig(base_url="http://b"),
        )
        assert split.has_distinct_background() is True

    def test_resolution_does_not_mutate_primary(self) -> None:
        llm = LLMConfig(model="m1", background=LLMConfig(model="m2"))
        llm.resolve_background()
        assert llm.model == "m1"
        assert llm.background is not None

    def test_defaults_are_present_in_root_config(self) -> None:
        config = PrometheusConfig()
        assert config.background.enabled is True
        assert config.background.max_trait_drift == 0.02


# ── Dreams ───────────────────────────────────────────────────────────────────


class TestDreams:
    """Dreams are composed by the LLM and stored as retrievable episodes."""

    async def test_dream_is_llm_composed(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        llm = BackgroundLLM()
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus, llm=llm,
        )

        dream = await background.dream()

        assert dream is not None
        assert dream.origin == "llm_composed"
        assert "recursion" in dream.content
        assert dream.themes == DREAM_PAYLOAD["themes"]
        assert dream.insights == DREAM_PAYLOAD["insights"]
        assert "dream" in llm.calls

    async def test_dream_is_stored_as_an_episode(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        dream = await background.dream()

        assert dream is not None and dream.episode_id
        stored = await episodic.retrieve_by_id(dream.episode_id)
        assert stored is not None
        assert stored["source"] == "dream"
        assert 0.0 < stored["importance"] <= 0.5
        assert "recursion" in stored["content"]

    async def test_stored_dream_is_retrievable(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        dream = await background.dream()
        assert dream is not None

        results = await episodic.retrieve(query="recursion folding terminal", limit=5)
        assert dream.episode_id in [r["id"] for r in results]

    async def test_dream_falls_back_to_concatenation_when_llm_fails(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        llm = BackgroundLLM(fail_on=("dream",))
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus, llm=llm,
        )

        dream = await background.dream()

        assert dream is not None
        assert dream.origin == "concatenation_fallback"
        assert dream.content  # the old connector-phrase path still produces one
        assert dream.episode_id

    async def test_dream_without_llm_uses_concatenation(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus, llm=None,
        )

        dream = await background.dream()

        assert dream is not None
        assert dream.origin == "concatenation_fallback"

    async def test_dream_needs_experience(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        assert await background.dream() is None

    async def test_dreams_do_not_feed_on_dreams(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=3)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        first = await background.dream()
        assert first is not None

        second = await background.dream()

        assert second is not None
        assert first.episode_id not in second.source_memories

    async def test_dream_event_records_inputs_and_outputs(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        source_ids = await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        dream = await background.dream(reason="rest_drive_high")

        events = [e for e in read_events(event_logger) if e["event_type"] == "background.dream"]
        assert len(events) == 1
        data = events[0]["data"]
        assert data["reason"] == "rest_drive_high"
        assert data["origin"] == "llm_composed"
        assert set(data["inputs"]["source_episode_ids"]) <= set(source_ids)
        assert data["outputs"]["episode_id"] == dream.episode_id
        assert data["outputs"]["themes"] == DREAM_PAYLOAD["themes"]

    async def test_dream_enters_working_memory(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        working = WorkingMemory(capacity=10)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            working_memory=working,
        )

        await background.dream()

        assert any("[Dream]" in item for item in working.get_context_strings(10))

    async def test_dream_tone_follows_source_valence(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        """Regression: retrieve_recent used to drop emotional_valence, so every
        dream's tone came out neutral regardless of what it dreamt about."""
        for i in range(4):
            await episodic.store(Episode(
                content=f"A painful failure number {i}",
                emotional_valence=-0.9,
                importance=0.6,
                source="tool_use",
            ))
        engine = DreamingEngine(episodic=episodic, semantic=semantic)

        dream = await engine.begin_dream_cycle()

        assert dream is not None
        assert dream.emotional_tone == "negative"


# ── Semantic consolidation, both directions ──────────────────────────────────


class TestConsolidation:
    """Episodes become graph knowledge, and graph knowledge reaches prompts."""

    async def test_concepts_and_relations_are_written(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        result = await background.consolidate()

        assert result["origin"] == "llm_extracted"
        assert result["concepts_added"] == 3
        assert result["relations_added"] == 2
        assert await semantic.get_concept("fractals") is not None
        relations = await semantic.get_relations(subject="mandelbrot")
        assert relations[0]["object"] == "fractals"

    async def test_relations_referencing_unknown_concepts_are_dropped(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        payload = {
            "concepts": [{"name": "fractals"}],
            "relations": [
                {"subject": "fractals", "predicate": "is_a", "object": "geometry"},
            ],
        }
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(consolidation=payload),
        )

        result = await background.consolidate()

        assert result["concepts_added"] == 1
        assert result["relations_added"] == 0

    async def test_caps_are_enforced(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        payload = {
            "concepts": [{"name": f"concept{i}"} for i in range(20)],
            "relations": [],
        }
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(consolidation=payload),
            config=background_config(max_concepts_per_cycle=4),
        )

        result = await background.consolidate()

        assert result["concepts_added"] == 4

    async def test_falls_back_to_word_frequency(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        """The baseline's only semantic writer is now actually called."""
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(fail_on=("consolidation",)),
        )

        result = await background.consolidate()

        assert result["origin"] == "frequency_fallback"
        assert result["concepts_added"] > 0
        assert await semantic.concept_count() > 0

    async def test_empty_payload_falls_back(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(consolidation={"concepts": [], "relations": []}),
        )

        result = await background.consolidate()

        assert result["origin"] == "frequency_fallback"

    async def test_consolidation_event_records_inputs_and_outputs(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        source_ids = await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.consolidate()

        events = [
            e for e in read_events(event_logger)
            if e["event_type"] == "background.consolidation"
        ]
        assert len(events) == 1
        data = events[0]["data"]
        assert set(data["inputs"]["episode_ids"]) == set(source_ids)
        assert data["outputs"]["concepts_added"] == 3
        assert {c["name"] for c in data["outputs"]["concepts"]} == {
            "fractals", "python", "mandelbrot",
        }

    async def test_recall_for_query_finds_relevant_knowledge(
        self, semantic,
    ) -> None:
        await semantic.add_concept(Concept(name="fractals", category="topic"))
        await semantic.add_concept(Concept(name="mandelbrot", category="topic"))
        await semantic.add_relation(Relation(
            subject="mandelbrot", predicate="is_a", object="fractals",
        ))

        knowledge = await semantic.recall_for_query(
            "Build a fractals renderer that draws the mandelbrot set",
        )

        names = {c["name"] for c in knowledge["concepts"]}
        assert {"fractals", "mandelbrot"} <= names
        assert any(f["predicate"] == "is_a" for f in knowledge["facts"])

    async def test_recall_ignores_irrelevant_knowledge(self, semantic) -> None:
        await semantic.add_concept(Concept(name="gardening", category="topic"))

        knowledge = await semantic.recall_for_query("distributed systems latency")

        assert knowledge["concepts"] == []
        assert knowledge["facts"] == []

    async def test_recall_handles_empty_query(self, semantic) -> None:
        assert await semantic.recall_for_query("") == {"concepts": [], "facts": []}

    def test_knowledge_reaches_the_system_prompt(self) -> None:
        builder = PromptBuilder()
        context = CognitiveContext(
            identity={"name": "Prometheus"},
            knowledge={
                "concepts": [{"name": "fractals"}, {"name": "mandelbrot"}],
                "facts": [{
                    "subject": "mandelbrot", "predicate": "is_a",
                    "object": "fractals", "confidence": 0.9,
                }],
            },
        )

        prompt = builder.build_system_prompt(context)

        assert "What You Know About This" in prompt
        assert "fractals" in prompt
        assert "mandelbrot is a fractals" in prompt

    def test_no_knowledge_means_no_section(self) -> None:
        builder = PromptBuilder()
        empty = builder.build_system_prompt(
            CognitiveContext(identity={"name": "Prometheus"}),
        )
        blank = builder.build_system_prompt(CognitiveContext(
            identity={"name": "Prometheus"},
            knowledge={"concepts": [], "facts": []},
        ))
        assert "What You Know About This" not in empty
        assert "What You Know About This" not in blank


# ── Identity reflection ──────────────────────────────────────────────────────


class TestIdentityReflection:
    """The baseline-dead mutation methods finally get called — and audited."""

    async def test_interests_values_and_narrative_are_applied(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        mutations = await background.reflect_on_identity()

        kinds = [m.kind for m in mutations]
        assert "interest_added" in kinds
        assert "value_added" in kinds
        assert "narrative_updated" in kinds
        assert identity.interests == ["fractal geometry", "shell scripting"]
        assert identity.values == ["finishing what I start"]
        assert "fractal renderer" in identity.self_narrative

    async def test_per_pass_caps_are_enforced(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                max_interests_per_pass=1, max_values_per_pass=0,
            ),
        )

        await background.reflect_on_identity()

        assert identity.interests == ["fractal geometry"]
        assert identity.values == []

    async def test_trait_drift_is_capped(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        before_openness = identity.openness
        before_conscientiousness = identity.conscientiousness
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        await background.reflect_on_identity()

        # 0.01 is under the cap and applies verbatim.
        assert identity.openness == pytest.approx(before_openness + 0.01)
        # 0.5 is wildly over the cap and is clamped to max_trait_drift.
        assert identity.conscientiousness == pytest.approx(
            before_conscientiousness + 0.02,
        )

    async def test_trait_drift_respects_configured_cap(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        before = identity.conscientiousness
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(max_trait_drift=0.005),
        )

        await background.reflect_on_identity()

        assert identity.conscientiousness == pytest.approx(before + 0.005)

    async def test_every_mutation_has_a_complete_audit_trail(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        source_ids = await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        await background.reflect_on_identity()

        events = [
            e for e in read_events(event_logger)
            if e["event_type"].startswith("identity.")
        ]
        assert events, "identity mutations must emit their own event types"
        for event in events:
            assert event["state_before"] is not None
            assert event["state_after"] is not None
            assert event["state_before"] != event["state_after"]
            assert event["data"]["episode_ids"], "must cite motivating episodes"
            assert set(event["data"]["episode_ids"]) <= set(source_ids)
            assert event["data"]["reasoning"]
            assert event["data"]["field"]

        types = {e["event_type"] for e in events}
        assert {
            "identity.interest_added",
            "identity.value_added",
            "identity.narrative_updated",
            "identity.trait_drifted",
        } <= types

    async def test_trait_event_records_requested_and_applied_drift(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.reflect_on_identity()

        clamped = [
            e for e in read_events(event_logger)
            if e["event_type"] == "identity.trait_drifted"
            and e["data"]["field"] == "conscientiousness"
        ]
        assert len(clamped) == 1
        assert "requested=+0.5000" in clamped[0]["data"]["detail"]
        assert "applied=+0.0200" in clamped[0]["data"]["detail"]

    async def test_no_user_interaction_means_no_relationship_mutation(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        """Reflecting on a quiet stretch must not manufacture familiarity."""
        await seed_episodes(episodic)  # all source="tool_use"
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        mutations = await background.reflect_on_identity()

        assert "interaction_recorded" not in [m.kind for m in mutations]
        assert identity.relationships == {}

    async def test_user_interaction_is_recorded_when_present(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=3)
        await episodic.store(Episode(
            content="They asked me what I was building.",
            source="message",
            importance=0.6,
        ))
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        mutations = await background.reflect_on_identity()

        assert "interaction_recorded" in [m.kind for m in mutations]
        relationship = identity.relationships["user"]
        assert relationship.interaction_count == 1
        assert relationship.sentiment == pytest.approx(0.2)
        assert relationship.notes == [IDENTITY_PAYLOAD["relationship_note"]]

    async def test_repeat_reflection_does_not_duplicate(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )

        await background.reflect_on_identity()
        second = await background.reflect_on_identity()

        assert identity.interests == ["fractal geometry", "shell scripting"]
        assert [m.kind for m in second] == ["trait_drifted", "trait_drifted"]

    async def test_goal_progress_is_part_of_the_reflection(
        self, episodic, semantic, identity, event_logger, event_bus, tmp_path,
    ) -> None:
        """The phase reflects on 'recent episodes AND goal progress'."""
        from prometheus.config import GoalsConfig
        from prometheus.core.goals import Goal, GoalSystem, NextAction

        goals = GoalSystem(GoalsConfig(db_path=str(tmp_path / "goals.db")))
        goals.store.save(Goal(
            title="Build a fractal renderer",
            ticks_invested=17,
            artifacts=["~/projects/fractals/render.py"],
            next_actions=[NextAction(description="tune the palette")],
        ))
        await seed_episodes(episodic)
        llm = BackgroundLLM()
        background = BackgroundCognition(
            background_config(), llm=llm, episodic=episodic, semantic=semantic,
            identity=identity, goal_system=goals, event_logger=event_logger,
            event_bus=event_bus,
        )

        messages = background._build_identity_messages(
            await episodic.retrieve_recent(limit=5),
        )

        prompt = messages[-1].content
        assert "What you have been pursuing" in prompt
        assert "Build a fractal renderer" in prompt
        assert "17 cycles invested" in prompt

    async def test_consolidation_prompt_mentions_the_active_goal(
        self, episodic, semantic, identity, event_logger, event_bus, tmp_path,
    ) -> None:
        from prometheus.config import GoalsConfig
        from prometheus.core.goals import Goal, GoalSystem

        goals = GoalSystem(GoalsConfig(db_path=str(tmp_path / "goals.db")))
        goal = Goal(title="Understand cellular automata")
        goals.store.save(goal)
        goals._active_goal = goal
        background = BackgroundCognition(
            background_config(), llm=BackgroundLLM(), episodic=episodic,
            semantic=semantic, identity=identity, goal_system=goals,
            event_logger=event_logger, event_bus=event_bus,
        )
        await seed_episodes(episodic)

        prompt = background._build_consolidation_messages(
            await episodic.retrieve_recent(limit=3),
        )[-1].content

        assert "Understand cellular automata" in prompt

    async def test_reflection_skipped_without_llm(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus, llm=None,
        )
        assert await background.reflect_on_identity() == []

    async def test_reflection_skipped_without_experience(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        assert await background.reflect_on_identity() == []

    async def test_identity_survives_a_snapshot_round_trip(
        self, episodic, semantic, identity, event_logger, event_bus, tmp_path,
    ) -> None:
        """Signature #2: what the background mind changes must persist."""
        from prometheus.core.self_state import (
            capture_self_state, restore_self_state,
        )
        from prometheus.core.drives import DriveSystem
        from prometheus.core.emotions import EmotionSystem

        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.reflect_on_identity()

        snapshot = capture_self_state(
            drives=DriveSystem(), emotions=EmotionSystem(), identity=identity,
            working_memory=WorkingMemory(), tick_number=1,
        )
        rebooted = Identity()
        restore_self_state(
            snapshot, drives=DriveSystem(), emotions=EmotionSystem(),
            identity=rebooted, working_memory=WorkingMemory(),
        )

        assert rebooted.interests == identity.interests
        assert rebooted.self_narrative == identity.self_narrative
        assert rebooted.openness == pytest.approx(identity.openness)


# ── Session summaries ────────────────────────────────────────────────────────


class TestSummaries:
    """Old episodes are compressed so retrieval stays sharp."""

    async def test_summary_compresses_old_episodes(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=5, age_seconds=7200)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                summary_min_episodes=3,
                summary_batch_size=3,
                summary_age_seconds=3600.0,
            ),
        )

        result = await background.summarize()

        assert result["origin"] == "llm_summarized"
        assert result["compressed"] == 3
        stored = await episodic.retrieve_by_id(result["episode_id"])
        assert stored is not None
        assert stored["source"] == "summary"
        assert SUMMARY_PAYLOAD["summary"] in stored["content"]

    async def test_originals_are_deleted_and_recorded_first(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        ids = await seed_episodes(episodic, count=4, age_seconds=7200)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                summary_min_episodes=3,
                summary_batch_size=3,
                summary_age_seconds=3600.0,
            ),
        )

        result = await background.summarize()

        assert result["deleted"] == 3
        for episode_id in ids[:3]:
            assert await episodic.retrieve_by_id(episode_id) is None
        # The event log is now the only record of what was compressed.
        events = [
            e for e in read_events(event_logger)
            if e["event_type"] == "background.summary"
        ]
        recorded = events[0]["data"]["inputs"]["episodes"]
        assert {r["id"] for r in recorded} == set(ids[:3])
        assert all(r["content"] for r in recorded)

    async def test_originals_kept_when_deletion_disabled(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        ids = await seed_episodes(episodic, count=4, age_seconds=7200)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                summary_min_episodes=3,
                summary_batch_size=3,
                summary_age_seconds=3600.0,
                delete_compressed_episodes=False,
            ),
        )

        result = await background.summarize()

        assert result["deleted"] == 0
        assert await episodic.retrieve_by_id(ids[0]) is not None

    async def test_recent_episodes_are_not_compressed(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=10, age_seconds=0)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                summary_min_episodes=3,
                summary_batch_size=3,
                summary_age_seconds=3600.0,
            ),
        )

        result = await background.summarize()

        assert result["compressed"] == 0
        assert result["origin"] == "not_enough_episodes"

    async def test_summary_falls_back_when_llm_fails(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=4, age_seconds=7200)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(fail_on=("summary",)),
            config=background_config(
                summary_min_episodes=3,
                summary_batch_size=3,
                summary_age_seconds=3600.0,
            ),
        )

        result = await background.summarize()

        assert result["origin"] == "concatenation_fallback"
        assert result["compressed"] == 3
        assert result["episode_id"]


# ── Cadence ──────────────────────────────────────────────────────────────────


class TestCadence:
    """Each rhythm runs on its own cycle count."""

    async def test_phases_run_on_their_cadence(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                dream_every_cycles=2,
                consolidate_every_cycles=3,
                identity_every_cycles=4,
                summarize_every_cycles=0,
            ),
        )

        ran = [sorted((await background.run_cycle()).phases_run) for _ in range(4)]

        assert ran[0] == []
        assert ran[1] == ["dream"]
        assert ran[2] == ["consolidation"]
        assert sorted(ran[3]) == ["dream", "identity_reflection"]

    async def test_zero_cadence_disables_a_phase(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                dream_every_cycles=0,
                consolidate_every_cycles=0,
                identity_every_cycles=0,
                summarize_every_cycles=0,
            ),
        )

        for _ in range(5):
            report = await background.run_cycle()
            assert report.phases_run == []
            assert "dream" in report.phases_skipped

    async def test_requested_dream_runs_off_cadence(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(
                dream_every_cycles=100,
                consolidate_every_cycles=0,
                identity_every_cycles=0,
                summarize_every_cycles=0,
            ),
        )

        assert (await background.run_cycle()).phases_run == []
        background.request_dream("rest_drive_high")
        assert (await background.run_cycle()).phases_run == ["dream"]
        # The request is consumed, not sticky.
        assert (await background.run_cycle()).phases_run == []

    async def test_cycle_event_is_logged(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.run_cycle()

        events = [
            e for e in read_events(event_logger)
            if e["event_type"] == "background.cycle"
        ]
        assert len(events) == 1
        assert events[0]["data"]["cycle"] == 1
        assert events[0]["data"]["duration_ms"] >= 0

    async def test_task_runs_cycles_on_its_own(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(cycle_interval=0.01, start_delay=0.0),
        )

        await background.start()
        assert background.is_running
        for _ in range(200):
            if background.cycle_number >= 2:
                break
            await asyncio.sleep(0.01)
        await background.stop()

        assert background.cycle_number >= 2
        assert not background.is_running

    async def test_disabled_background_never_starts(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(enabled=False),
        )
        await background.start()
        assert not background.is_running
        await background.stop()

    async def test_stop_is_idempotent(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.stop()
        await background.start()
        await background.stop()
        await background.stop()
        assert not background.is_running


# ── Failure isolation ────────────────────────────────────────────────────────


class TestFailureIsolation:
    """A broken background mind logs loudly and changes nothing else."""

    async def test_one_failing_phase_does_not_stop_the_others(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic, count=5, age_seconds=7200)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(fail_on=("identity",)),
            config=background_config(
                summary_min_episodes=3, summary_batch_size=3,
                summary_age_seconds=3600.0,
            ),
        )

        report = await background.run_cycle()

        assert report.phases_failed == ["identity_reflection"]
        assert sorted(report.phases_run) == ["consolidation", "dream", "summary"]
        assert report.dream_id
        assert report.concepts_added == 3

    async def test_phase_failure_is_logged_as_an_event(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(fail_on=("identity",)),
        )
        await background.run_cycle()

        failures = [
            e for e in read_events(event_logger)
            if e["event_type"] == "background.phase_failed"
        ]
        assert len(failures) == 1
        assert failures[0]["data"]["phase"] == "identity_reflection"
        assert "mock background failure" in failures[0]["data"]["error"]

    async def test_task_survives_a_cycle_that_raises(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            config=background_config(cycle_interval=0.01, start_delay=0.0),
        )
        calls = {"n": 0}
        original = background.run_cycle

        async def exploding_cycle():
            calls["n"] += 1
            if calls["n"] <= 2:
                raise RuntimeError("catastrophic background failure")
            return await original()

        background.run_cycle = exploding_cycle  # type: ignore[method-assign]

        await background.start()
        for _ in range(200):
            if calls["n"] >= 4:
                break
            await asyncio.sleep(0.01)
        still_running = background.is_running
        await background.stop()

        assert calls["n"] >= 4, "task must keep cycling after a raising cycle"
        assert still_running

    async def test_broken_event_logger_does_not_break_a_cycle(
        self, episodic, semantic, identity, event_bus,
    ) -> None:
        class BrokenLogger:
            async def log_background_event(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("disk on fire")

            async def log_identity_event(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("disk on fire")

        await seed_episodes(episodic)
        background = BackgroundCognition(
            background_config(),
            llm=BackgroundLLM(),
            episodic=episodic,
            semantic=semantic,
            identity=identity,
            event_bus=event_bus,
            event_logger=BrokenLogger(),
        )

        report = await background.run_cycle()

        assert "dream" in report.phases_run
        assert report.phases_failed == []


# ── Loop integration ─────────────────────────────────────────────────────────


def make_loop(tmp_path: Path, background_llm: LLMProvider | None = None):
    """A consciousness loop wired to isolated stores and mock providers."""
    config = PrometheusConfig()
    config.persistence.enabled = False
    config.memory.episodic_db_path = str(tmp_path / "chroma")
    config.memory.semantic_db_path = str(tmp_path / "semantic.db")
    config.goals.db_path = str(tmp_path / "goals.db")
    config.background.start_delay = 0.0
    config.background.cycle_interval = 0.01

    return ConsciousnessLoop(
        config=config,
        llm=ForegroundLLM(),
        event_bus=EventBus(namespace="test"),
        event_logger=EventLogger(log_path=str(tmp_path / "events.jsonl")),
        tool_registry=ToolRegistry(),
        background_llm=background_llm if background_llm is not None else BackgroundLLM(),
    )


class TestLoopIntegration:
    """The background mind runs beside the loop, never inside it."""

    async def test_loop_starts_and_stops_the_background_mind(
        self, tmp_path: Path,
    ) -> None:
        loop = make_loop(tmp_path)
        await loop.start()
        try:
            assert loop.background_mind is not None
            assert loop.background_mind.is_running
        finally:
            await loop.stop()
        assert not loop.background_mind.is_running

    async def test_rest_drive_requests_a_dream_without_blocking_the_tick(
        self, tmp_path: Path,
    ) -> None:
        """A dream is a real LLM call now; the tick asks for one, it does not
        wait for one."""
        slow_llm = BackgroundLLM(delay=0.5)
        loop = make_loop(tmp_path, background_llm=slow_llm)
        await loop.start()
        try:
            loop._drives.get_drive("rest").value = 0.95
            started = time.perf_counter()
            await loop.tick()
            elapsed = time.perf_counter() - started
        finally:
            await loop.stop()

        assert elapsed < 0.4, f"tick blocked on the background mind ({elapsed:.2f}s)"

    async def test_bare_loop_still_dreams_inline(self, tmp_path: Path) -> None:
        """With no background mind running, the original rest-triggered path
        still produces a dream — behaviour is added, never removed."""
        loop = make_loop(tmp_path)
        loop._config.background.enabled = False
        for i in range(4):
            await loop._episodic.store(Episode(
                content=f"Something happened, number {i}",
                importance=0.6, source="tool_use",
            ))
        await loop.start()
        try:
            loop._drives.get_drive("rest").value = 0.95
            await loop.tick()
        finally:
            await loop.stop()

        assert loop._dreaming.get_summary()["total_dreams"] >= 1

    async def test_background_failure_does_not_stop_the_loop(
        self, tmp_path: Path,
    ) -> None:
        loop = make_loop(
            tmp_path,
            background_llm=BackgroundLLM(
                fail_on=("dream", "consolidation", "identity", "summary"),
            ),
        )
        await loop.start()
        try:
            for i in range(6):
                await loop._episodic.store(Episode(
                    content=f"Experience {i}", importance=0.6, source="tool_use",
                ))
            await asyncio.sleep(0.05)
            state = await loop.tick()
        finally:
            await loop.stop()

        assert state.tick_number >= 1
        assert loop.background_mind is not None
        assert loop.background_mind.cycle_number >= 1

    async def test_consolidated_knowledge_reaches_a_foreground_prompt(
        self, tmp_path: Path,
    ) -> None:
        """The phase's headline requirement: concepts written by the background
        mind subsequently appear in a foreground prompt."""
        loop = make_loop(tmp_path)
        for i in range(4):
            await loop._episodic.store(Episode(
                content=f"I rendered a fractal, attempt {i}",
                importance=0.6, source="tool_use",
            ))

        background = loop.background_mind
        assert background is not None
        result = await background.consolidate()
        assert result["concepts_added"] == 3

        # A goal makes the retrieval query about fractals.
        from prometheus.core.goals import Goal, NextAction
        goal = Goal(
            title="Build a fractals renderer",
            description="Draw the mandelbrot set in python",
            next_actions=[NextAction(description="render a frame")],
        )
        loop.goal_system.store.save(goal)
        loop.goal_system._active_goal = goal

        from prometheus.core.consciousness import Perception
        await loop._remember(Perception(summary="working"))
        context = loop._build_cognitive_context([])
        prompt = loop._prompt_builder.build_system_prompt(context)

        assert "What You Know About This" in prompt
        assert "fractals" in prompt
        assert "mandelbrot is a fractals" in prompt

    async def test_no_knowledge_leaves_the_prompt_unchanged(
        self, tmp_path: Path,
    ) -> None:
        loop = make_loop(tmp_path)
        from prometheus.core.consciousness import Perception
        await loop._remember(Perception(summary="nothing"))
        context = loop._build_cognitive_context([])

        assert context.get("knowledge") is None
        assert "What You Know About This" not in (
            loop._prompt_builder.build_system_prompt(context)
        )

    async def test_full_simulated_run_produces_every_background_output(
        self, tmp_path: Path,
    ) -> None:
        """End-to-end: dream episode + graph concepts + audited identity
        mutation, all from one simulated run with mocked LLMs."""
        loop = make_loop(tmp_path)
        loop._config.background.summary_min_episodes = 3
        loop._config.background.summary_batch_size = 3
        loop._config.background.summary_age_seconds = 3600.0
        for i in range(6):
            await loop._episodic.store(Episode(
                content=f"I used shell on the fractals project, step {i}",
                timestamp=time.time() - 7200 + i,
                importance=0.6, source="tool_use",
            ))

        background = loop.background_mind
        assert background is not None
        background._config.dream_every_cycles = 1
        background._config.consolidate_every_cycles = 1
        background._config.identity_every_cycles = 1
        background._config.summarize_every_cycles = 1

        report = await background.run_cycle()

        assert report.phases_failed == []
        # A stored dream episode.
        assert report.dream_id
        dream_episode = await loop._episodic.retrieve_by_id(report.dream_id)
        assert dream_episode is not None and dream_episode["source"] == "dream"
        # Concepts in semantic memory.
        assert await loop._semantic.concept_count() >= 3
        # An identity mutation with an audit trail.
        assert report.identity_mutations > 0
        assert loop._identity.interests
        events = read_events(loop._event_logger)
        identity_events = [
            e for e in events if e["event_type"].startswith("identity.")
        ]
        assert identity_events
        assert all(e["data"]["episode_ids"] for e in identity_events)
        # And every background output has its own event type.
        types = {e["event_type"] for e in events}
        assert {
            "background.cycle", "background.dream",
            "background.consolidation", "background.summary",
            "background.identity_reflection",
        } <= types


# ── API surface ──────────────────────────────────────────────────────────────


class TestBackgroundAPI:
    """`GET /api/background` makes the off-tick subsystem inspectable live."""

    def _client(self, loop: ConsciousnessLoop):
        from unittest.mock import MagicMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from prometheus.api.routes import router

        app = FastAPI()
        app.include_router(router, prefix="/api")
        prometheus = MagicMock()
        prometheus.consciousness = loop
        prometheus.config = loop._config
        app.state.prometheus = prometheus
        return TestClient(app)

    async def test_background_state_is_exposed(self, tmp_path: Path) -> None:
        loop = make_loop(tmp_path)
        await seed_episodes(loop._episodic)
        background = loop.background_mind
        assert background is not None
        background._config.dream_every_cycles = 1
        await background.run_cycle()

        response = self._client(loop).get("/api/background")

        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is True
        assert body["cycle_number"] == 1
        assert body["totals"]["dreams"] == 1
        assert body["recent_dreams"][0]["origin"] == "llm_composed"
        assert body["knowledge_graph"]["total_concepts"] >= 0

    async def test_reports_when_no_background_mind_is_attached(
        self, tmp_path: Path,
    ) -> None:
        loop = make_loop(tmp_path)
        loop._background = None

        body = self._client(loop).get("/api/background").json()

        assert body["enabled"] is False
        assert body["running"] is False


# ── Helpers ──────────────────────────────────────────────────────────────────


class TestHelpers:
    """Small pure functions, exercised directly."""

    def test_clean_strings_dedupes_and_caps(self) -> None:
        assert _clean_strings(["a", " a ", "b", "c"], 2) == ["a", "b"]

    def test_clean_strings_handles_non_lists(self) -> None:
        assert _clean_strings(None, 3) == []
        assert _clean_strings("not a list", 3) == []
        assert _clean_strings(["a"], 0) == []

    def test_all_big_five_traits_are_driftable(self) -> None:
        identity = Identity()
        for trait in DRIFTABLE_TRAITS:
            assert hasattr(identity, trait)

    async def test_get_summary_reports_state(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        await background.run_cycle()

        summary = background.get_summary()

        assert summary["cycle_number"] == 1
        assert summary["has_llm"] is True
        assert summary["totals"]["dreams"] == 1
        assert summary["last_cycle"]["cycle"] == 1
        assert summary["cadence"]["dream_every_cycles"] == 1


class TestBusPayloadsForTheFeed:
    """Phase 6: the Observer's Background Mind feed reads the bus, not the log.

    The JSONL event stays the full record; the bus carries a compact version
    with enough substance to render. A payload that shrinks back to
    `{cycle, reason}` leaves the feed showing empty cards.
    """

    async def _bus_events(
        self, background: BackgroundCognition, event_bus: EventBus,
    ) -> dict[str, dict[str, Any]]:
        received: dict[str, dict[str, Any]] = {}

        async def handler(event: str, data: dict[str, Any]) -> None:
            received[event] = data

        await event_bus.on("background.*", handler)
        await event_bus.on("identity.*", handler)
        await background.run_cycle()
        return received

    async def test_dream_payload_carries_the_dream(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        received = await self._bus_events(background, event_bus)

        dream = received["background.dream"]
        assert dream["content"]
        assert dream["origin"] in ("llm_composed", "concatenation_fallback")
        assert "themes" in dream and "episode_id" in dream

    async def test_consolidation_payload_carries_the_counts(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        received = await self._bus_events(background, event_bus)

        consolidation = received["background.consolidation"]
        assert consolidation["concepts_added"] >= 1
        assert isinstance(consolidation["concept_names"], list)
        assert consolidation["episode_count"] >= 1

    async def test_identity_payload_carries_its_evidence(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        """Hard Constraint 5 reaches the UI: mutations arrive with episode IDs."""
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
        )
        received = await self._bus_events(background, event_bus)

        mutations = {
            event: data for event, data in received.items()
            if event.startswith("identity.")
        }
        assert mutations, "identity reflection produced no mutation events"
        for data in mutations.values():
            assert data["field"]
            assert data["episode_ids"]
            assert "before" in data and "after" in data

    async def test_phase_failure_payload_names_the_phase(
        self, episodic, semantic, identity, event_logger, event_bus,
    ) -> None:
        await seed_episodes(episodic)
        background = make_background(
            episodic, semantic, identity, event_logger, event_bus,
            llm=BackgroundLLM(fail_on=("identity",)),
        )
        received = await self._bus_events(background, event_bus)

        failure = received["background.phase_failed"]
        assert failure["phase"] == "identity_reflection"
        assert "mock background failure" in failure["error"]
