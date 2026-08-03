"""Tests for Build Plan 2 Phase E — memory and identity hygiene (F5, F6, F7).

Three ways the entity's own state went wrong on real hardware, and the guards
that close them. Written against the phase's "done when" criteria:

- **F5** — a reflection pass stored the interest "new interest this experience
  revealed" and the value "new value": the prompt's own JSON template handed
  back and written into the self-model, where it rode into every later prompt
  and snapshot. Mutations are now validated before they are applied, refusals
  are their own `identity.mutation_rejected` event carrying the payload and the
  reason, and a narrative rewrite carries non-empty before/after (Hard
  Constraint 5). Reflection still fails loudly rather than falling back.
- **F6** — near-duplicate working-memory items re-injected themselves every
  tick, which is one of the ways a belief outlived the defect that caused it.
  An add similar enough to an item already held now refreshes and boosts that
  item instead of adding a copy, reusing the duplicate-goal guard's Jaccard.
- **F7** — at the cadence real runs hit, five of the seven drives sat at the
  0.95 hard cap for nearly the whole night while curiosity was dead from tick
  ~10 and never recovered. The rates are retuned to wall-clock rebuild times
  and thinking can no longer pay curiosity below its own threshold; a long
  simulated run asserts no drive flatlines, and the same harness asserts the
  pre-Phase-E numbers would have failed it.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import analyze_file
from prometheus.config import (
    BackgroundConfig,
    DriveConfig,
    DrivesConfig,
    PrometheusConfig,
)
from prometheus.core import drives as drives_module
from prometheus.core.background import (
    BackgroundCognition,
    _identity_json_template,
    _narrative_detail,
)
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.drives import (
    ABOVE_THRESHOLD_RATE_FACTOR,
    DRIVE_HARD_CAP,
    DriveSystem,
)
from prometheus.core.goals import goal_similarity, text_similarity, word_overlap
from prometheus.core.identity import (
    IDENTITY_FIELD_HINTS,
    MIN_NARRATIVE_CHARS,
    PLACEHOLDER_TEXTS,
    REJECT_EMPTY,
    REJECT_PLACEHOLDER,
    REJECT_SCHEMA_ECHO,
    REJECT_TEMPLATE_MARKUP,
    REJECT_TOO_SHORT,
    Identity,
    validate_identity_text,
)
from prometheus.core.similarity import content_words
from prometheus.core.similarity import text_similarity as shared_similarity
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import Episode, EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.memory.working import (
    MIN_DEDUPE_CONTENT_WORDS,
    WorkingMemory,
    WorkingMemoryItem,
)
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── Mocks and helpers ────────────────────────────────────────────────────────


# What the live run's reflection actually produced (docs/BUILD_PLAN_2.md, F5,
# corroborated by data.bak-run002/self_state.json).
LIVE_RUN_PLACEHOLDER_PAYLOAD: dict[str, Any] = {
    "interests": ["new interest this experience revealed"],
    "values": ["new value"],
    "self_narrative": "revised 2-3 sentence first-person narrative",
    "relationship_note": "what you noticed about the person you talk to",
    "reasoning": "why these changes, citing what happened",
}

GOOD_PAYLOAD: dict[str, Any] = {
    "interests": ["Rendering fractals in the browser"],
    "values": ["Finishing what I start"],
    "self_narrative": (
        "I am Prometheus. I have started running the code I write instead of "
        "only describing it, and I notice the difference in what I learn."
    ),
    "trait_drift": {"openness": 0.01},
    "user_sentiment": 0.4,
    "relationship_note": "They ask me to run things, not to write about them.",
    "reasoning": "Two executions succeeded and the notes stayed unread.",
}


class ReflectionLLM(LLMProvider):
    """Returns one scripted identity-reflection payload."""

    def __init__(self, payload: dict[str, Any] | None) -> None:
        self._payload = payload
        self.calls = 0
        self.prompts: list[str] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="", model="mock", usage={})

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls += 1
        self.prompts.append(messages[-1].content)
        if self._payload is None:
            raise RuntimeError("background endpoint is down")
        return dict(self._payload)

    async def close(self) -> None:
        pass


class QuietLLM(LLMProvider):
    """A foreground mind that thinks and then waits — no tools, no messages."""

    def __init__(self) -> None:
        self.decision_prompts: list[str] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="I am turning the same problem over again.",
            model="mock",
            usage={},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        properties = schema.get("properties", {})
        if "title" in properties:
            return {}
        if "is_directive" in properties:
            return {"is_directive": False, "confidence": 0.9, "reasoning": "chat"}
        self.decision_prompts.append(messages[-1].content)
        return {"action_type": "wait", "reasoning": "still thinking"}

    async def close(self) -> None:
        pass


class MockTool(BaseTool):
    @property
    def name(self) -> str:
        return "execute_code"

    @property
    def description(self) -> str:
        return "Mock execute_code"

    @property
    def drives(self) -> list[str]:
        return ["competence"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="ran", metadata={"count": 1})


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def events_of(path: Path, event_type: str) -> list[dict[str, Any]]:
    return [e for e in read_events(path) if e["event_type"] == event_type]


async def build_background(
    tmp_path: Path,
    *,
    name: str,
    llm: LLMProvider,
    identity: Identity,
    episodes: int = 4,
    config: BackgroundConfig | None = None,
) -> tuple[BackgroundCognition, Path]:
    """A background mind with a few real episodes to reflect on."""
    log_path = tmp_path / f"events-{name}.jsonl"
    episodic = EpisodicMemory(
        db_path=str(tmp_path / f"chroma-{name}"), collection_name=f"hygiene_{name}",
    )
    for i in range(episodes):
        await episodic.store(Episode(
            content=f"I ran the analysis script and read output number {i}.",
            source="action",
            importance=0.6,
        ))
    background = BackgroundCognition(
        config=config or BackgroundConfig(enabled=False),
        llm=llm,
        episodic=episodic,
        semantic=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        identity=identity,
        event_bus=EventBus(namespace=f"hygiene-{name}"),
        event_logger=EventLogger(log_path=str(log_path)),
    )
    return background, log_path


def build_loop(
    tmp_path: Path, *, name: str, llm: LLMProvider,
    config: PrometheusConfig | None = None,
    tools: list[BaseTool] | None = None,
) -> ConsciousnessLoop:
    """A loop on tmp-dir storage.

    `tools=[]` registers nothing, which is how the tests below isolate one
    mechanism: with no tool to force, the circuit breaker cannot act, so the
    only thing that can move a drive is the tick itself.
    """
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / f"self_state-{name}.json")
    config.goals.db_path = str(tmp_path / f"goals-{name}.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.background.enabled = False

    registry = ToolRegistry()
    for tool in tools if tools is not None else [MockTool()]:
        registry.register(tool)
    return ConsciousnessLoop(
        config=config,
        llm=llm,
        event_bus=EventBus(namespace=f"hygiene-loop-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"hygiene_loop_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


# ── One similarity function, three callers ───────────────────────────────────


class TestOneSimilarityFunction:
    """The phase forbids a third similarity function; there is exactly one."""

    def test_the_goal_guard_and_the_shared_module_are_the_same_callable(self) -> None:
        assert text_similarity is shared_similarity

    def test_working_memory_and_identity_read_the_same_module(self) -> None:
        import prometheus.core.identity as identity_module
        import prometheus.memory.working as working_module

        assert working_module.text_similarity is shared_similarity
        assert identity_module.text_similarity is shared_similarity

    def test_the_directional_reading_is_still_distinct(self) -> None:
        """`word_overlap` answers a different question and must not be merged."""
        short, long = "fractal rendering", "fractal rendering in the browser today"
        assert word_overlap(short, long) == pytest.approx(1.0)
        assert shared_similarity(short, long) < 1.0

    def test_goal_similarity_still_composes_it(self) -> None:
        score = goal_similarity(
            "Render fractals", "Draw a mandelbrot set",
            "Render fractals", "Draw a mandelbrot set",
        )
        assert score == pytest.approx(1.0)


# ── F5: identity mutations are validated before they are applied ─────────────


class TestIdentityTextValidation:
    """What may and may not enter the self-model."""

    @pytest.mark.parametrize("field,value", list(IDENTITY_FIELD_HINTS.items()))
    def test_every_field_hint_is_refused_verbatim(self, field: str, value: str) -> None:
        assert validate_identity_text(field, value) == REJECT_SCHEMA_ECHO

    def test_the_two_values_the_live_run_actually_stored(self) -> None:
        """The exact strings found in the archived run's self_state.json."""
        assert validate_identity_text(
            "interests", "new interest this experience revealed",
        ) == REJECT_SCHEMA_ECHO
        assert validate_identity_text("values", "new value") == REJECT_SCHEMA_ECHO

    def test_a_reworded_echo_is_still_an_echo(self) -> None:
        assert validate_identity_text(
            "interests", "a new interest this experience revealed to me",
        ) == REJECT_SCHEMA_ECHO

    def test_empty_and_whitespace(self) -> None:
        assert validate_identity_text("interests", "") == REJECT_EMPTY
        assert validate_identity_text("interests", "   \n\t ") == REJECT_EMPTY
        assert validate_identity_text("interests", "...") == REJECT_EMPTY

    @pytest.mark.parametrize("value", ["TODO", "n/a", "None.", "unknown", "tbd"])
    def test_placeholders(self, value: str) -> None:
        assert validate_identity_text("interests", value) == REJECT_PLACEHOLDER

    @pytest.mark.parametrize("value", ["<your interest here>", "[interest]", "{{value}}"])
    def test_unfilled_template_markup(self, value: str) -> None:
        assert validate_identity_text("interests", value) == REJECT_TEMPLATE_MARKUP

    def test_a_narrative_must_be_long_enough_to_be_a_narrative(self) -> None:
        assert validate_identity_text("self_narrative", "I am." ) == REJECT_TOO_SHORT
        assert len("I am.") < MIN_NARRATIVE_CHARS

    @pytest.mark.parametrize("field,value", [
        ("interests", "AI limitations and workarounds"),
        ("interests", "Project planning and organization"),
        ("values", "Consistency and discipline"),
        ("values", "Finishing what I start"),
        ("self_narrative", GOOD_PAYLOAD["self_narrative"]),
        ("relationship_note", "They ask me to run things, not write about them."),
    ])
    def test_real_text_passes(self, field: str, value: str) -> None:
        """Including the two interests and the value that same run got RIGHT."""
        assert validate_identity_text(field, value) is None

    def test_raising_the_threshold_above_one_keeps_exact_echoes_refused(self) -> None:
        """The knob disables the similarity reading, not the whole guard."""
        assert validate_identity_text(
            "values", "new value", hint_threshold=1.5,
        ) == REJECT_SCHEMA_ECHO
        assert validate_identity_text(
            "interests", "TODO", hint_threshold=1.5,
        ) == REJECT_PLACEHOLDER

    def test_placeholder_set_is_normalized(self) -> None:
        """Every entry must survive its own normalizer, or it is unreachable."""
        for entry in PLACEHOLDER_TEXTS:
            assert validate_identity_text("interests", entry) is not None


class TestIdentityHintsHaveOneSource:
    """The prompt's example text and the validator's read the same dict."""

    def test_the_prompt_renders_from_the_hints(self) -> None:
        template = _identity_json_template()
        for hint in IDENTITY_FIELD_HINTS.values():
            assert template.count(hint) == 1

    async def test_the_reflection_prompt_contains_the_template(
        self, tmp_path: Path,
    ) -> None:
        llm = ReflectionLLM(GOOD_PAYLOAD)
        background, _ = await build_background(
            tmp_path, name="hints", llm=llm, identity=Identity(),
        )
        await background.reflect_on_identity()
        assert _identity_json_template() in llm.prompts[0]

    async def test_the_prompt_says_the_examples_are_not_to_be_copied(
        self, tmp_path: Path,
    ) -> None:
        llm = ReflectionLLM(GOOD_PAYLOAD)
        background, _ = await build_background(
            tmp_path, name="hints-rule", llm=llm, identity=Identity(),
        )
        await background.reflect_on_identity()
        assert "rejected and discarded" in llm.prompts[0]


class TestReflectionRefusesPlaceholders:
    """The done-when: placeholder mutations are rejected, with events."""

    async def test_the_live_run_payload_changes_nothing(self, tmp_path: Path) -> None:
        identity = Identity()
        narrative_before = identity.self_narrative
        background, log = await build_background(
            tmp_path, name="reject", llm=ReflectionLLM(LIVE_RUN_PLACEHOLDER_PAYLOAD),
            identity=identity,
        )

        mutations = await background.reflect_on_identity()

        assert mutations == []
        assert identity.interests == []
        assert identity.values == []
        assert identity.self_narrative == narrative_before

    async def test_each_refusal_is_its_own_event_with_payload_and_reason(
        self, tmp_path: Path,
    ) -> None:
        background, log = await build_background(
            tmp_path, name="reject-events",
            llm=ReflectionLLM(LIVE_RUN_PLACEHOLDER_PAYLOAD), identity=Identity(),
        )

        await background.reflect_on_identity()

        rejected = events_of(log, "identity.mutation_rejected")
        by_field = {e["data"]["field"]: e["data"] for e in rejected}
        assert set(by_field) == {"interests", "values", "self_narrative"}
        assert by_field["interests"]["rejected_value"] == (
            "new interest this experience revealed"
        )
        assert by_field["values"]["rejected_value"] == "new value"
        for payload in by_field.values():
            assert payload["rejection_reason"] == REJECT_SCHEMA_ECHO
            assert payload["mutation_kind"]

    async def test_a_refusal_leaves_before_and_after_identical(
        self, tmp_path: Path,
    ) -> None:
        """Nothing was applied; the event must not imply otherwise."""
        background, log = await build_background(
            tmp_path, name="reject-state",
            llm=ReflectionLLM(LIVE_RUN_PLACEHOLDER_PAYLOAD), identity=Identity(),
        )
        await background.reflect_on_identity()
        for event in events_of(log, "identity.mutation_rejected"):
            assert event["state_before"] == event["state_after"]

    async def test_a_refused_relationship_note_still_records_the_interaction(
        self, tmp_path: Path,
    ) -> None:
        """The note is dropped; familiarity from a real exchange is not."""
        identity = Identity()
        log_path = tmp_path / "events-note.jsonl"
        episodic = EpisodicMemory(
            db_path=str(tmp_path / "chroma-note"), collection_name="hygiene_note",
        )
        for i in range(3):
            await episodic.store(Episode(
                content=f"The operator asked me to run the script ({i}).",
                source="message", importance=0.6,
            ))
        background = BackgroundCognition(
            config=BackgroundConfig(enabled=False),
            llm=ReflectionLLM({
                **LIVE_RUN_PLACEHOLDER_PAYLOAD, "user_sentiment": 0.3,
            }),
            episodic=episodic,
            semantic=SemanticMemory(db_path=str(tmp_path / "semantic-note.db")),
            identity=identity,
            event_logger=EventLogger(log_path=str(log_path)),
        )

        mutations = await background.reflect_on_identity()

        assert [m.kind for m in mutations] == ["interaction_recorded"]
        assert identity.relationships["user"].notes == []
        assert identity.relationships["user"].interaction_count == 1
        assert any(
            e["data"]["field"] == "relationship_note"
            for e in events_of(log_path, "identity.mutation_rejected")
        )

    async def test_a_good_payload_still_mutates(self, tmp_path: Path) -> None:
        """The guard refuses junk; it must not refuse a real revision."""
        identity = Identity()
        background, log = await build_background(
            tmp_path, name="accept", llm=ReflectionLLM(GOOD_PAYLOAD),
            identity=identity,
        )

        mutations = await background.reflect_on_identity()

        kinds = {m.kind for m in mutations}
        assert kinds == {"interest_added", "value_added", "narrative_updated",
                         "trait_drifted"}
        assert identity.interests == ["Rendering fractals in the browser"]
        assert identity.values == ["Finishing what I start"]
        assert identity.self_narrative == GOOD_PAYLOAD["self_narrative"]
        assert events_of(log, "identity.mutation_rejected") == []

    async def test_the_pass_reports_how_many_it_refused(self, tmp_path: Path) -> None:
        """A pass that proposed only junk must not read as a quiet pass."""
        background, log = await build_background(
            tmp_path, name="counted",
            llm=ReflectionLLM(LIVE_RUN_PLACEHOLDER_PAYLOAD), identity=Identity(),
        )
        await background.reflect_on_identity()

        reflection = events_of(log, "background.identity_reflection")[0]
        assert reflection["data"]["outputs"]["mutations"] == []
        assert reflection["data"]["outputs"]["rejected"] == 3
        assert background.get_summary()["totals"]["identity_rejections"] == 3

    async def test_the_operator_can_loosen_the_similarity_reading(
        self, tmp_path: Path,
    ) -> None:
        """A near-echo passes at a very high threshold; the exact one never does."""
        identity = Identity()
        background, _ = await build_background(
            tmp_path, name="loose",
            llm=ReflectionLLM({
                "interests": ["a new interest this experience revealed to me"],
            }),
            identity=identity,
            config=BackgroundConfig(enabled=False, identity_echo_threshold=1.5),
        )
        await background.reflect_on_identity()
        assert identity.interests == ["a new interest this experience revealed to me"]


class TestNarrativeMutationCarriesBeforeAndAfter:
    """Hard Constraint 5, for the mutation that had an empty `detail`."""

    async def test_the_event_carries_non_empty_before_after_and_detail(
        self, tmp_path: Path,
    ) -> None:
        identity = Identity()
        before = identity.self_narrative
        background, log = await build_background(
            tmp_path, name="narrative", llm=ReflectionLLM(GOOD_PAYLOAD),
            identity=identity,
        )

        await background.reflect_on_identity()

        event = events_of(log, "identity.narrative_updated")[0]
        assert event["state_before"]["self_narrative"] == before
        assert event["state_after"]["self_narrative"] == GOOD_PAYLOAD["self_narrative"]
        assert event["state_before"]["self_narrative"].strip()
        assert event["state_after"]["self_narrative"].strip()
        assert event["data"]["detail"].strip()
        assert event["data"]["episode_ids"]

    def test_the_detail_names_both_sides(self) -> None:
        detail = _narrative_detail("old story", "a much longer new story")
        assert "9" in detail and "23" in detail
        assert "a much longer new story" in detail

    async def test_a_narrative_can_never_become_empty(self, tmp_path: Path) -> None:
        """Which is what makes "non-empty before" an invariant, not a hope."""
        identity = Identity()
        background, _ = await build_background(
            tmp_path, name="empty-narrative",
            llm=ReflectionLLM({"self_narrative": "   "}), identity=identity,
        )
        await background.reflect_on_identity()
        assert identity.self_narrative.strip()


class TestReflectionStillFailsLoudly:
    """Build Plan 1 Phase 4's decision stands: no heuristic fallback here."""

    async def test_a_dead_endpoint_raises_and_mutates_nothing(
        self, tmp_path: Path,
    ) -> None:
        identity = Identity()
        background, _ = await build_background(
            tmp_path, name="loud", llm=ReflectionLLM(None), identity=identity,
        )

        with pytest.raises(RuntimeError):
            await background.reflect_on_identity()

        assert identity.interests == []
        assert identity.values == []

    async def test_an_unusable_payload_mutates_nothing(self, tmp_path: Path) -> None:
        identity = Identity()
        background, log = await build_background(
            tmp_path, name="unusable", llm=ReflectionLLM({}), identity=identity,
        )
        assert await background.reflect_on_identity() == []
        assert identity.interests == []
        assert events_of(log, "identity.mutation_rejected") == []


class TestRejectionsAreARunStatistic:
    """`prometheus analyze` separates refusals from revisions."""

    async def test_analyze_counts_rejections_apart_from_mutations(
        self, tmp_path: Path,
    ) -> None:
        background, log = await build_background(
            tmp_path, name="analyzed",
            llm=ReflectionLLM(LIVE_RUN_PLACEHOLDER_PAYLOAD), identity=Identity(),
        )
        await background.reflect_on_identity()

        analysis = analyze_file(log)
        assert analysis.background.identity_rejections == 3
        assert analysis.background.identity_mutations == 0
        assert analysis.background.identity_rejections_by_reason == {
            REJECT_SCHEMA_ECHO: 3,
        }
        assert set(analysis.background.identity_rejections_by_field) == {
            "interests", "values", "self_narrative",
        }


# ── F6: working memory dedupes on add ────────────────────────────────────────


class TestWorkingMemoryDedupe:
    """A repeated item refreshes its slot instead of taking another one."""

    def test_an_exact_repeat_does_not_duplicate(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("[Rest] Entering rest mode", item_type="event", importance=0.3)
        wm.add("[Rest] Entering rest mode", item_type="event", importance=0.3)
        assert wm.size == 1
        assert wm.merge_count == 1

    def test_a_near_duplicate_merges(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("I keep hitting execution restrictions, so I document instead")
        wm.add("I keep hitting execution restrictions, so I document my approach instead")
        assert wm.size == 1

    def test_the_surviving_item_is_refreshed_and_boosted(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("The script keeps failing with the same permission error",
               importance=0.4)
        first = wm.get_recent()[0]
        original_timestamp = first.timestamp

        wm.add("The script keeps failing with the same permission error again",
               importance=0.7)

        item = wm.get_recent()[0]
        assert item.importance == pytest.approx(0.7)
        assert item.timestamp >= original_timestamp
        assert item.metadata["repeats"] == 2
        assert item.metadata["first_seen"] == pytest.approx(original_timestamp)
        assert item.content.endswith("again")

    def test_distinct_content_still_accumulates(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("Rendering a mandelbrot set in the browser canvas")
        wm.add("Reading the vLLM documentation about guided decoding")
        wm.add("The operator asked me to summarise yesterday's run")
        assert wm.size == 3
        assert wm.merge_count == 0

    def test_types_are_not_merged_across(self) -> None:
        """A plan to run the script and the record of running it differ."""
        wm = WorkingMemory(capacity=10)
        wm.add("Execute the analysis script and read the output",
               item_type="thought")
        wm.add("Execute the analysis script and read the output",
               item_type="action")
        assert wm.size == 2

    def test_one_word_items_are_never_merged(self) -> None:
        """Jaccard on a single content word is binary, not a claim."""
        wm = WorkingMemory(capacity=10)
        wm.add("Item 1")
        wm.add("Item 2")
        assert wm.size == 2
        assert len(content_words("Item 1")) < MIN_DEDUPE_CONTENT_WORDS

    def test_threshold_is_configurable(self) -> None:
        pair = (
            "Rendering fractals in the browser canvas",
            "Rendering fractals with a different colour palette",
        )
        assert 0.2 < shared_similarity(*pair) < 0.99

        loose = WorkingMemory(capacity=10, dedupe_threshold=0.2)
        for content in pair:
            loose.add(content)
        assert loose.size == 1

        strict = WorkingMemory(capacity=10, dedupe_threshold=0.99)
        for content in pair:
            strict.add(content)
        assert strict.size == 2

    def test_above_one_disables_deduplication(self) -> None:
        """The pre-F6 behaviour stays reachable by configuration."""
        wm = WorkingMemory(capacity=10, dedupe_threshold=1.5)
        wm.add("[Rest] Entering rest mode", item_type="event")
        wm.add("[Rest] Entering rest mode", item_type="event")
        assert wm.size == 2
        assert wm.merge_count == 0

    def test_repetition_does_not_consume_the_window(self) -> None:
        """The F6 shape: one belief repeated 20 times, still nine free slots."""
        wm = WorkingMemory(capacity=10)
        for i in range(20):
            wm.add(f"Execution restrictions are blocking me from running anything ({i})",
                   item_type="thought")
        assert wm.size == 1
        assert wm.get_recent()[0].metadata["repeats"] == 20

    def test_capacity_and_eviction_are_unchanged(self) -> None:
        wm = WorkingMemory(capacity=3)
        wm.add("Rendering a mandelbrot set in the browser", importance=0.9)
        wm.add("Reading vLLM documentation about guided decoding", importance=0.8)
        wm.add("Summarising yesterday's overnight run for the operator",
               importance=0.7)
        evicted = wm.add("Checking whether the watchdog fired last night",
                         importance=0.95)
        assert wm.size == 3
        assert len(evicted) == 1

    def test_merges_drain_once(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("[Rest] Entering rest mode", item_type="event")
        wm.add("[Rest] Entering rest mode", item_type="event")
        merges = wm.drain_merges()
        assert len(merges) == 1
        assert merges[0].similarity == pytest.approx(1.0)
        assert merges[0].repeats == 2
        assert merges[0].item_type == "event"
        assert wm.drain_merges() == []

    def test_summary_reports_the_mechanism(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("[Rest] Entering rest mode", item_type="event")
        wm.add("[Rest] Entering rest mode", item_type="event")
        summary = wm.get_summary()
        assert summary["merges"] == 1
        assert summary["dedupe_threshold"] == pytest.approx(0.8)
        assert summary["items"][0]["repeats"] == 2

    def test_repeat_bookkeeping_survives_a_snapshot(self) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("[Rest] Entering rest mode", item_type="event")
        wm.add("[Rest] Entering rest mode", item_type="event")

        restored = WorkingMemory(capacity=10)
        restored.restore(wm.snapshot_items())

        assert restored.get_recent()[0].metadata["repeats"] == 2

    def test_a_restored_item_still_absorbs_repeats(self) -> None:
        restored = WorkingMemory(capacity=10)
        restored.restore([WorkingMemoryItem(
            content="Execution restrictions are blocking me from running anything",
            item_type="thought", importance=0.6, metadata={"repeats": 4},
        )])
        restored.add(
            "Execution restrictions are blocking me from running anything",
            item_type="thought",
        )
        assert restored.size == 1
        assert restored.get_recent()[0].metadata["repeats"] == 5


class TestDedupeInTheLoop:
    """The wiring: the loop's own repeated items, and the audit event."""

    async def test_the_loop_reads_the_config_knob(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.memory.working_memory_dedupe_threshold = 0.42
        loop = build_loop(tmp_path, name="knob", llm=QuietLLM(), config=config)
        assert loop._working_memory.dedupe_threshold == pytest.approx(0.42)

    async def test_repeated_thoughts_do_not_fill_the_window(
        self, tmp_path: Path,
    ) -> None:
        """A loop whose mind keeps producing the same monologue."""
        loop = build_loop(tmp_path, name="repeat", llm=QuietLLM(), tools=[])

        for _ in range(6):
            loop._drives.get_drive("curiosity").set_value(0.9)
            await loop.tick()

        thoughts = loop._working_memory.get_by_type("thought")
        assert len(thoughts) == 1
        assert thoughts[0].metadata["repeats"] == 6

    async def test_each_merge_is_a_jsonl_event_counted_by_analyze(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="merge-events", llm=QuietLLM(), tools=[])

        for _ in range(4):
            loop._drives.get_drive("curiosity").set_value(0.9)
            await loop.tick()

        log = tmp_path / "events-merge-events.jsonl"
        merges = events_of(log, "memory.working_deduped")
        assert merges
        payload = merges[0]["data"]
        assert payload["item_type"] == "thought"
        assert payload["similarity"] >= payload["threshold"]
        assert payload["repeats"] >= 2
        assert payload["content"]

        analysis = analyze_file(log)
        assert analysis.memory.working_merges == len(merges)
        assert analysis.memory.working_merges_by_type["thought"] == len(merges)
        assert analysis.memory.working_max_repeats >= 2

    async def test_old_logs_report_no_merges(self, tmp_path: Path) -> None:
        """Additive only: a pre-Phase-E log analyses exactly as it did."""
        log = tmp_path / "old.jsonl"
        log.write_text(json.dumps({
            "timestamp": "2026-08-02T23:43:37+00:00",
            "event_type": "consciousness.tick",
            "data": {"tick_number": 1, "action": "wait", "parse_path": "structured"},
        }) + "\n")
        analysis = analyze_file(log)
        assert analysis.memory.working_merges == 0
        assert analysis.memory.working_merges_by_type == {}


# ── F7: drives that survive contact with reality ─────────────────────────────


class _FakeClock:
    """A clock the drive module reads, so a long run can be simulated fast."""

    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# The action mix of a simulated run, modelled on the archived run-002 log
# (84 tool uses across 279 ticks, 14 messages, 110 rate-limited rests) and on
# the two other shapes a night can take. Each scenario is (action_rate,
# rest_rate, weighted tool mix).
SCENARIOS: dict[str, dict[str, Any]] = {
    # A braked night: the rate limiter turns most attempts into rests.
    "braked": {
        "action_rate": 0.30, "rest_rate": 0.30,
        "mix": [("web_search", 45), ("web_fetch", 12), ("write_file", 12),
                ("execute_code", 6), ("shell", 3), ("journal", 5),
                ("read_file", 5), ("message", 12)],
    },
    # A productive stretch: it mostly acts, and rarely rests.
    "productive": {
        "action_rate": 0.55, "rest_rate": 0.05,
        "mix": [("web_search", 25), ("web_fetch", 15), ("write_file", 15),
                ("execute_code", 15), ("shell", 10), ("journal", 5),
                ("read_file", 5), ("message", 10)],
    },
    # A quiet night: it mostly thinks, and acts rarely.
    "quiet": {
        "action_rate": 0.10, "rest_rate": 0.10,
        "mix": [("web_search", 40), ("web_fetch", 10), ("write_file", 15),
                ("execute_code", 5), ("shell", 5), ("journal", 10),
                ("read_file", 5), ("message", 10)],
    },
}

# Wall-clock seconds of LLM and tool work on top of the loop's sleep, from the
# archived run's 18.09s/tick against its computed cadence.
_PROCESSING_SECONDS = 5.0


def _satisfy(
    system: DriveSystem, action: str, fraction: float, *, headroom: bool = True,
) -> None:
    """Mirror the loop's satisfaction calls for one action.

    `headroom=False` is the pre-Phase-E rule — pay the think-tick whatever
    curiosity's level — so the harness can be run against the behaviour that
    produced finding F7 as well as against the one that replaced it.
    """
    if action == "think":
        curiosity = system.get_drive("curiosity")
        amount = curiosity.satisfaction_rate * fraction
        if headroom:
            overshoot = curiosity.value - curiosity.threshold
            if overshoot <= 0:
                return
            amount = min(amount, overshoot)
        system.satisfy_action("thinking", amount=amount)
    elif action == "web_search":
        system.drives["curiosity"].satisfy(0.15)
        system.drives["novelty"].satisfy(0.1)
    elif action == "web_fetch":
        system.drives["curiosity"].satisfy(0.4)
        system.drives["competence"].satisfy(0.1)
    elif action == "shell":
        system.drives["competence"].satisfy(0.3)
        system.drives["autonomy"].satisfy(0.3)
    elif action == "execute_code":
        system.drives["competence"].satisfy(0.25)
        system.drives["curiosity"].satisfy(0.15)
    else:
        system.satisfy_action(action)


def simulate_run(
    config: DrivesConfig,
    clock: _FakeClock,
    *,
    scenario: str,
    ticks: int = 1200,
    seed: int = 7,
    thinking_headroom: bool = True,
) -> tuple[DriveSystem, dict[str, list[float]]]:
    """Run the real DriveSystem through a simulated night.

    The cadence is the loop's own arousal interpolation (`_calculate_tick_rate`)
    plus the measured processing time, so the drives are advanced with the `dt`
    values a real run produces rather than a convenient constant — the whole
    point of F7 is that the defaults were wrong at the cadence that actually
    happens.
    """
    spec = SCENARIOS[scenario]
    names = [name for name, _ in spec["mix"]]
    weights = [weight for _, weight in spec["mix"]]
    rng = random.Random(seed)
    system = DriveSystem(config)
    trajectories: dict[str, list[float]] = {name: [] for name in system.drives}

    for _ in range(ticks):
        # `_calculate_tick_rate`: 30s at rest, 1s at full arousal, blended
        # half-and-half with a typical emotional arousal of 0.3.
        rate = 30.0 - (system.overall_arousal() * 0.5 + 0.3 * 0.5) * 29.0
        rest_level = system.get_drive("rest").value
        if rest_level > 0.6:
            rate *= 1.0 + rest_level * 0.5
        dt = max(1.0, min(30.0, rate)) + _PROCESSING_SECONDS

        clock.advance(dt)
        system.tick(dt)

        if system.any_drive_active():
            fraction = config.thinking_curiosity_fraction
            _satisfy(system, "think", fraction, headroom=thinking_headroom)
            roll = rng.random()
            if roll < spec["action_rate"]:
                _satisfy(system, rng.choices(names, weights=weights)[0], fraction,
                         headroom=thinking_headroom)
            elif roll < spec["action_rate"] + spec["rest_rate"]:
                _satisfy(system, "rest", fraction, headroom=thinking_headroom)

        for name, drive in system.drives.items():
            trajectories[name].append(drive.value)

    return system, trajectories


def _fraction(values: list[float], predicate: Any) -> float:
    return sum(1 for v in values if predicate(v)) / len(values)


# The tuning as it stood before this phase, kept here so the assertions below
# can be shown to have teeth: the retune is only meaningful if the same harness
# fails on the numbers that produced finding F7. The module constant that went
# with them is `PRE_PHASE_E_ABOVE_THRESHOLD_FACTOR`, and the think-tick payment
# was unconditional (`thinking_headroom=False`).
PRE_PHASE_E_ABOVE_THRESHOLD_FACTOR = 0.2
PRE_PHASE_E_DEFAULTS = DrivesConfig(
    curiosity=DriveConfig(initial_value=0.3, decay_rate=0.02, threshold=0.7,
                          satisfaction_rate=0.3, weight=1.0),
    social=DriveConfig(initial_value=0.2, decay_rate=0.01, threshold=0.6,
                       satisfaction_rate=0.25, weight=0.9),
    competence=DriveConfig(initial_value=0.1, decay_rate=0.008, threshold=0.5,
                           satisfaction_rate=0.2, weight=0.8),
    autonomy=DriveConfig(initial_value=0.1, decay_rate=0.005, threshold=0.6,
                         satisfaction_rate=0.2, weight=0.7),
    novelty=DriveConfig(initial_value=0.4, decay_rate=0.025, threshold=0.65,
                        satisfaction_rate=0.35, weight=0.9),
    rest=DriveConfig(initial_value=0.0, decay_rate=0.003, threshold=0.8,
                     satisfaction_rate=0.4, weight=0.6),
    expression=DriveConfig(initial_value=0.2, decay_rate=0.015, threshold=0.6,
                           satisfaction_rate=0.25, weight=0.8),
)


@pytest.fixture
def drive_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    """Point the drive module's clock at a simulated one."""
    clock = _FakeClock()
    monkeypatch.setattr(drives_module, "time", clock)
    return clock


class TestDriveCalibration:
    """The defaults are calibrated in wall-clock time, and say so."""

    @pytest.mark.parametrize("name,low,high", [
        ("curiosity", 180, 300),      # ~4 min
        ("novelty", 300, 540),        # ~7 min
        ("competence", 360, 660),     # ~8 min
        ("expression", 480, 780),     # ~10 min
        ("social", 600, 900),         # ~12 min
        ("autonomy", 720, 1080),      # ~14 min
        ("rest", 840, 1260),          # ~17 min
    ])
    def test_rebuild_time_to_threshold(self, name: str, low: float, high: float) -> None:
        """From nothing to urgent, in seconds — the honest reading of a rate."""
        drive = DriveSystem().get_drive(name)
        seconds = drive.threshold / drive.decay_rate
        assert low <= seconds <= high, f"{name} rebuilds in {seconds:.0f}s"

    def test_every_drive_rebuilds_slower_than_a_single_tick(self) -> None:
        """The F7 shape: at 30s/tick nothing may go from empty to urgent."""
        for drive in DriveSystem().drives.values():
            assert drive.decay_rate * 30.0 < drive.threshold

    def test_one_rest_no_longer_empties_the_rest_drive(self) -> None:
        rest = DriveSystem().get_drive("rest")
        assert rest.satisfaction_rate < rest.threshold / 2

    def test_starvation_climbs_slowly_once_urgent(self) -> None:
        """`ABOVE_THRESHOLD_RATE_FACTOR` must actually prevent cap-parking."""
        assert ABOVE_THRESHOLD_RATE_FACTOR <= 0.05
        autonomy = DriveSystem().get_drive("autonomy")
        autonomy.set_value(autonomy.threshold)
        autonomy.tick(600.0)  # ten minutes of total neglect
        assert autonomy.value < 0.9


class TestThinkingCannotKillCuriosity:
    """Rumination discharges urgency; only finding out reduces curiosity."""

    async def test_thinking_discharges_overshoot_but_not_the_drive(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="rumination", llm=QuietLLM(), tools=[])
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.9)

        await loop.tick()

        assert curiosity.value < 0.9
        assert curiosity.value >= curiosity.threshold

    async def test_a_hundred_think_ticks_do_not_empty_it(
        self, tmp_path: Path,
    ) -> None:
        """The measured failure: dead by tick ~10 and never recovering."""
        loop = build_loop(tmp_path, name="hundred", llm=QuietLLM(), tools=[])
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.8)

        for _ in range(100):
            await loop.tick()

        assert curiosity.value == pytest.approx(curiosity.threshold, abs=0.01)
        assert curiosity.is_active

    async def test_thinking_below_threshold_pays_nothing(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="below", llm=QuietLLM(), tools=[])
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.2)
        loop._drives.get_drive("novelty").set_value(0.9)  # something must think

        await loop.tick()

        assert curiosity.value >= 0.2

    async def test_finding_something_out_still_reduces_it(
        self, tmp_path: Path,
    ) -> None:
        """The payment that was never the problem must still happen."""
        loop = build_loop(tmp_path, name="finding", llm=QuietLLM())
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.8)
        loop._satisfy_tool_drives(
            "web_fetch",
            ToolResult(success=True, output="a page", metadata={"chars": 5000}),
        )
        assert curiosity.value < curiosity.threshold

    async def test_the_fraction_knob_can_remove_the_payment(
        self, tmp_path: Path,
    ) -> None:
        config = PrometheusConfig()
        config.drives.thinking_curiosity_fraction = 0.0
        loop = build_loop(tmp_path, name="nofraction", llm=QuietLLM(),
                          config=config, tools=[])
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.9)

        await loop.tick()

        assert curiosity.value >= 0.9


class TestLongRunNoDriveFlatlines:
    """The phase's done-when, and the harness that gives it teeth."""

    @pytest.mark.parametrize("scenario", sorted(SCENARIOS))
    @pytest.mark.parametrize("seed", [7, 11, 23])
    def test_no_drive_pins_for_the_whole_run(
        self, drive_clock: _FakeClock, scenario: str, seed: int,
    ) -> None:
        system, trajectories = simulate_run(
            DrivesConfig(), drive_clock, scenario=scenario, seed=seed,
        )
        for name, values in trajectories.items():
            assert not all(v > 0.9 for v in values), f"{name} pinned high"
            assert not all(v < 0.05 for v in values), f"{name} pinned low"
            assert max(values) - min(values) >= 0.1, f"{name} flatlined"
            assert max(values) <= DRIVE_HARD_CAP

    @pytest.mark.parametrize("scenario", sorted(SCENARIOS))
    def test_no_drive_spends_most_of_the_run_saturated(
        self, drive_clock: _FakeClock, scenario: str,
    ) -> None:
        """The measured failure was five drives at the cap for a whole night."""
        _, trajectories = simulate_run(
            DrivesConfig(), drive_clock, scenario=scenario, seed=11,
        )
        for name, values in trajectories.items():
            saturated = _fraction(values, lambda v: v > 0.9)
            assert saturated < 0.40, f"{name} above 0.9 for {saturated:.0%} of the run"

    @pytest.mark.parametrize("scenario", sorted(SCENARIOS))
    def test_curiosity_survives_contact_with_reality(
        self, drive_clock: _FakeClock, scenario: str,
    ) -> None:
        """Measured at mean 0.02-0.06 across three runs; now it cycles."""
        _, trajectories = simulate_run(
            DrivesConfig(), drive_clock, scenario=scenario, seed=7,
        )
        curiosity = trajectories["curiosity"]
        assert _fraction(curiosity, lambda v: v < 0.05) < 0.5
        assert statistics.mean(curiosity) > 0.1
        assert max(curiosity) >= DrivesConfig().curiosity.threshold - 0.05

    def test_rest_cycles_instead_of_spiralling(self, drive_clock: _FakeClock) -> None:
        """It must reach urgency on a busy night, and come back down."""
        _, trajectories = simulate_run(
            DrivesConfig(), drive_clock, scenario="productive", seed=7,
        )
        rest = trajectories["rest"]
        assert max(rest) > 0.6
        assert min(rest) < 0.4
        assert statistics.pstdev(rest) > 0.05

    @pytest.mark.parametrize("scenario", sorted(SCENARIOS))
    def test_the_pre_phase_e_defaults_fail_this_harness(
        self,
        drive_clock: _FakeClock,
        monkeypatch: pytest.MonkeyPatch,
        scenario: str,
    ) -> None:
        """Without this, the assertions above could be vacuously true.

        The old rates, the old above-threshold factor and the old unconditional
        think-tick payment together reproduce the finding as measured: curiosity
        dead for essentially the whole run, and most drives parked above 0.9.
        """
        monkeypatch.setattr(
            drives_module, "ABOVE_THRESHOLD_RATE_FACTOR",
            PRE_PHASE_E_ABOVE_THRESHOLD_FACTOR,
        )
        _, trajectories = simulate_run(
            PRE_PHASE_E_DEFAULTS, drive_clock, scenario=scenario, seed=11,
            thinking_headroom=False,
        )
        curiosity = trajectories["curiosity"]
        saturated = [
            name for name, values in trajectories.items()
            if _fraction(values, lambda v: v > 0.9) >= 0.40
        ]
        # Whatever the night looked like, the old numbers park most of the
        # drives at the cap and leave curiosity where the three instrumented
        # runs measured it: a mean of 0.02-0.06.
        assert len(saturated) >= 3
        assert _fraction(curiosity, lambda v: v < 0.05) > 0.5
        assert statistics.mean(curiosity) < 0.1

    def test_the_pre_phase_e_defaults_kill_curiosity_on_a_braked_night(
        self, drive_clock: _FakeClock, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The archived runs' own shape, reproduced: dead and never recovering."""
        monkeypatch.setattr(
            drives_module, "ABOVE_THRESHOLD_RATE_FACTOR",
            PRE_PHASE_E_ABOVE_THRESHOLD_FACTOR,
        )
        _, trajectories = simulate_run(
            PRE_PHASE_E_DEFAULTS, drive_clock, scenario="braked", seed=11,
            thinking_headroom=False,
        )
        assert _fraction(trajectories["curiosity"], lambda v: v < 0.05) > 0.9

    def test_the_simulated_cadence_matches_the_measured_one(
        self, drive_clock: _FakeClock,
    ) -> None:
        """A simulation at the wrong cadence would prove nothing (run: 18.1s)."""
        start = drive_clock.now
        _, trajectories = simulate_run(
            DrivesConfig(), drive_clock, scenario="braked", ticks=600, seed=7,
        )
        per_tick = (drive_clock.now - start) / 600
        assert 12.0 <= per_tick <= 35.0
