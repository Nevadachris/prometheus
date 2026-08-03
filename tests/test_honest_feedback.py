"""Tests for Build Plan 2 Phase C — honest feedback (F3, F4).

Two silences are closed here, and the tests are written against the phase's
"done when" criteria:

- **F3** — a tool call whose arguments failed validation became a WAIT with no
  feedback. The entity chose to act, nothing happened, and it had no way to
  learn that the arguments were the problem. Now the refusal explains itself in
  the next tick's perception summary and decision prompt — naming the tool, the
  missing parameters and a valid call taken from the decision prompt's own
  examples — and is absent when nothing was downgraded.
- **F4** — a rate-limited substitution read back to the entity as a rest it had
  chosen, so it invented explanations for its own quietness. Now the perception
  summary names the limit and when the next slot frees, the action result says
  what was withheld instead of "Entered rest mode", and the outcome appraisal
  of a withheld rest differs from a chosen one.

`parse_path="rate_limited_rest"` and every existing event are unchanged
(Hard Constraint 5): what changed is what the entity is told, not what the log
records about the mechanism.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import ARG_DOWNGRADE_SUFFIX, analyze_file
from prometheus.config import PrometheusConfig, SafetyConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.decision import (
    ARG_DOWNGRADE_PATH,
    ActionType,
    ArgDowngrade,
    Decision,
    DecisionEngine,
)
from prometheus.core.emotions import appraise_action_outcome
from prometheus.core.goals import Goal
from prometheus.core.safety import RATE_LIMITED_REST_PATH, WithheldAction
from prometheus.core.self_state import LoopSnapshot, SelfStateStore
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import (
    TOOL_ARG_EXAMPLES,
    CognitiveContext,
    PromptBuilder,
    format_tool_examples,
    tool_example_call,
)
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── Mocks and helpers ────────────────────────────────────────────────────────


SPAWN_PAYLOAD: dict[str, Any] = {
    "title": "Run the analysis script",
    "description": "Execute the script and read what it prints.",
    "open_questions": ["What does the script output?"],
    "next_actions": [
        {"description": "Run the script", "tool": "execute_code"},
    ],
    "drives_served": {"curiosity": 0.8, "competence": 0.7},
}


class ScriptedLLM(LLMProvider):
    """Returns a queued decision payload per decision call, and records prompts.

    The last payload repeats once the script runs out, so a test can drive as
    many ticks as it likes after the interesting one.
    """

    def __init__(self, decisions: list[dict[str, Any]]) -> None:
        self._decisions = list(decisions)
        self.decision_prompts: list[str] = []
        self.thought_prompts: list[str] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.thought_prompts.append(messages[-1].content)
        return LLMResponse(
            content="I should run that script and see what it prints.",
            model="mock-model",
            usage={"input_tokens": 5, "output_tokens": 10},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        properties = schema.get("properties", {})
        if "title" in properties:
            return dict(SPAWN_PAYLOAD)
        if "is_directive" in properties:
            return {"is_directive": False, "confidence": 0.9, "reasoning": "chat"}
        self.decision_prompts.append(messages[-1].content)
        payload = (
            self._decisions.pop(0) if len(self._decisions) > 1
            else (self._decisions[0] if self._decisions else {})
        )
        return dict(payload)

    async def close(self) -> None:
        pass


class NamedMockTool(BaseTool):
    """Mock tool with a configurable name."""

    def __init__(self, tool_name: str = "execute_code") -> None:
        self._name = tool_name
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Mock {self._name}"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "competence"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="ran fine", metadata={"count": 1})


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def events_of(path: Path, event_type: str) -> list[dict[str, Any]]:
    return [e for e in read_events(path) if e["event_type"] == event_type]


def build_loop(
    tmp_path: Path,
    *,
    name: str,
    llm: LLMProvider,
    tools: list[BaseTool] | None = None,
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop on tmp-dir storage, with a scripted mind."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / f"self_state-{name}.json")
    config.goals.db_path = str(tmp_path / f"goals-{name}.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.background.enabled = False

    registry = ToolRegistry()
    for tool in tools if tools is not None else [NamedMockTool("execute_code")]:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm,
        event_bus=EventBus(namespace=f"test-feedback-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"feedback_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


# ── The tool-example source of truth ─────────────────────────────────────────


class TestToolExamplesHaveOneSource:
    """The prompt's examples and the correction's example are the same text.

    The phase says the downgrade explanation must reference the existing
    per-tool examples rather than duplicating them: an entity shown two
    different shapes for the same call learns from neither.
    """

    def test_the_decision_prompt_renders_from_the_dict(self) -> None:
        text = PromptBuilder().build_decision_prompt(
            CognitiveContext(drives={"curiosity": 0.8}),
            thought="what now",
            available_tools=[{"name": "execute_code", "description": "run"}],
        )[-1].content
        assert format_tool_examples() in text

    def test_every_example_appears_exactly_once(self) -> None:
        text = PromptBuilder().build_decision_prompt(
            CognitiveContext(drives={"curiosity": 0.8}),
            thought="what now",
            available_tools=[{"name": "execute_code", "description": "run"}],
        )[-1].content
        for name, example in TOOL_ARG_EXAMPLES.items():
            assert text.count(f"- {name}: {example}") == 1

    def test_the_correction_uses_the_same_example(self) -> None:
        downgrade = ArgDowngrade(tool_name="execute_code", missing_params=["code"])
        assert TOOL_ARG_EXAMPLES["execute_code"] in downgrade.explain()
        assert tool_example_call("execute_code") in downgrade.explain()

    def test_an_unknown_tool_names_its_parameters_instead(self) -> None:
        """No example is better than an invented one — the params still land."""
        downgrade = ArgDowngrade(tool_name="api_call", missing_params=["url"])
        assert tool_example_call("api_call") is None
        assert "url" in downgrade.explain()
        assert "api_call" in downgrade.explain()

    def test_the_examples_cover_the_tools_that_can_downgrade(self) -> None:
        """A downgrade is only possible for a tool with required params."""
        from prometheus.core.decision import TOOL_REQUIRED_PARAMS

        uncovered = set(TOOL_REQUIRED_PARAMS) - set(TOOL_ARG_EXAMPLES)
        # api_call is deliberately absent (it has no prompt example); anything
        # else appearing here means the two lists have drifted.
        assert uncovered == {"api_call"}


# ── F3: the arg downgrade explains itself ────────────────────────────────────


class TestArgDowngradeRecord:
    """The record that survives the substituted WAIT."""

    def test_downgrade_captures_tool_missing_and_supplied(self) -> None:
        engine = DecisionEngine(llm=None)
        decision = Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="execute_code",
            tool_args={"language": "python"},
        )
        result = engine._validate_tool_args(decision, [])

        assert result.action_type == ActionType.WAIT
        assert result.arg_downgrade is not None
        assert result.arg_downgrade.tool_name == "execute_code"
        assert result.arg_downgrade.missing_params == ["code"]
        assert result.arg_downgrade.supplied_args == {"language": "python"}

    def test_a_valid_call_records_no_downgrade(self) -> None:
        engine = DecisionEngine(llm=None)
        decision = Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="execute_code",
            tool_args={"code": "print(1)"},
        )
        result = engine._validate_tool_args(decision, [])

        assert result.action_type == ActionType.TOOL_USE
        assert result.arg_downgrade is None

    def test_defaulted_params_are_not_a_downgrade(self) -> None:
        """write_file generates a path; that is a fix, not a refusal."""
        engine = DecisionEngine(llm=None)
        decision = Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="write_file",
            tool_args={"content": "hello"},
        )
        result = engine._validate_tool_args(decision, [])

        assert result.action_type == ActionType.TOOL_USE
        assert result.arg_downgrade is None

    def test_large_args_are_truncated_in_the_record(self) -> None:
        """The record rides in the prompt, the event and the snapshot."""
        engine = DecisionEngine(llm=None)
        decision = Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="execute_code",
            tool_args={"notes": "x" * 5000},
        )
        result = engine._validate_tool_args(decision, [])

        assert len(result.arg_downgrade.supplied_args["notes"]) == 200

    def test_non_string_args_survive_as_previews(self) -> None:
        engine = DecisionEngine(llm=None)
        decision = Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="execute_code",
            tool_args={"timeout": 30, "flags": ["a", "b"]},
        )
        result = engine._validate_tool_args(decision, [])

        assert result.arg_downgrade.supplied_args["timeout"] == "30"
        assert result.arg_downgrade.supplied_args["flags"] == '["a", "b"]'

    def test_explanation_names_tool_missing_and_supplied(self) -> None:
        downgrade = ArgDowngrade(
            tool_name="web_fetch",
            missing_params=["url"],
            supplied_args={"page": "2"},
        )
        text = downgrade.explain()

        assert "web_fetch" in text
        assert "url" in text
        assert "page" in text
        assert "WAIT" in text

    @pytest.mark.asyncio
    async def test_the_provenance_suffix_is_unchanged(self) -> None:
        """Old logs are counted by this exact string; it must not move."""
        assert ARG_DOWNGRADE_PATH == "+arg_downgrade_wait"
        assert ARG_DOWNGRADE_SUFFIX == ARG_DOWNGRADE_PATH

        llm = ScriptedLLM([{
            "action_type": "tool_use",
            "tool_name": "execute_code",
            "tool_args": {},
            "reasoning": "run it",
        }])
        engine = DecisionEngine(llm=llm)
        decision = await engine.decide(
            CognitiveContext(drives={"curiosity": 0.9}),
            thought="run the script",
            available_tools=[{"name": "execute_code", "description": "run"}],
        )

        assert decision.parse_path == "structured+arg_downgrade_wait"
        assert decision.arg_downgrade is not None


class TestArgDowngradeInThePrompt:
    """Done when (a): the reason appears next tick, and only then."""

    TOOLS = [{"name": "execute_code", "description": "Run code", "drives": ["competence"]}]

    def prompt_text(self, **context_keys: Any) -> str:
        return PromptBuilder().build_decision_prompt(
            CognitiveContext(
                identity={"name": "Prometheus"},
                emotions={"valence": 0.1, "arousal": 0.4, "dominance": 0.5},
                drives={"competence": 0.8},
                **context_keys,
            ),
            thought="I still want to run that script.",
            available_tools=self.TOOLS,
        )[-1].content

    def test_absent_when_nothing_downgraded(self) -> None:
        assert "REJECTED BEFORE IT RAN" not in self.prompt_text()

    def test_present_when_a_downgrade_is_pending(self) -> None:
        note = ArgDowngrade(
            tool_name="execute_code", missing_params=["code"],
        ).explain()
        text = self.prompt_text(arg_downgrade_note=note)

        assert "REJECTED BEFORE IT RAN" in text
        assert "execute_code" in text
        assert TOOL_ARG_EXAMPLES["execute_code"] in text

    def test_it_appears_once(self) -> None:
        text = self.prompt_text(arg_downgrade_note="you sent no code")
        assert text.count("REJECTED BEFORE IT RAN") == 1

    @pytest.mark.asyncio
    async def test_the_next_tick_prompt_carries_the_reason(
        self, tmp_path: Path,
    ) -> None:
        """The done-when, end to end through the loop.

        Tick 1: the model chooses execute_code with no code and the call is
        refused. Tick 2: the decision prompt it is given says so, names the
        tool, and shows a valid call. Tick 3 (a good call ran): the block is
        gone, because the correction was for the call it just made.
        """
        llm = ScriptedLLM([
            {"action_type": "tool_use", "tool_name": "execute_code",
             "tool_args": {"language": "python"}, "reasoning": "run it"},
            {"action_type": "tool_use", "tool_name": "execute_code",
             "tool_args": {"code": "print(1)"}, "reasoning": "run it properly"},
            {"action_type": "wait", "reasoning": "thinking"},
        ])
        loop = build_loop(tmp_path, name="downgrade-prompt", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)

        await loop.tick()
        assert loop._last_decision.action_type == ActionType.WAIT
        assert loop._last_arg_downgrade is not None
        assert loop._tools.get("execute_code").calls == []

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        second_prompt = llm.decision_prompts[1]
        assert "REJECTED BEFORE IT RAN" in second_prompt
        assert "execute_code" in second_prompt
        assert "code" in second_prompt
        assert TOOL_ARG_EXAMPLES["execute_code"] in second_prompt
        assert "REJECTED BEFORE IT RAN" not in llm.decision_prompts[0]

        # The corrected call ran, so the correction is spent.
        assert loop._tools.get("execute_code").calls == [{"code": "print(1)"}]
        assert loop._last_arg_downgrade is None

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        assert "REJECTED BEFORE IT RAN" not in llm.decision_prompts[2]

    @pytest.mark.asyncio
    async def test_the_next_tick_perception_carries_the_reason(
        self, tmp_path: Path,
    ) -> None:
        """The thought that precedes the decision is told too."""
        llm = ScriptedLLM([
            {"action_type": "tool_use", "tool_name": "execute_code",
             "tool_args": {}, "reasoning": "run it"},
        ])
        loop = build_loop(tmp_path, name="downgrade-perception", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        perception = await loop._perceive(1.0)
        assert "REJECTED BEFORE IT RAN" in perception.summary
        assert "execute_code" in perception.summary


class TestArgDowngradeIsAudited:
    """The log gains the content of a refusal, not just its provenance."""

    @pytest.mark.asyncio
    async def test_the_event_names_the_tool_and_the_missing_args(
        self, tmp_path: Path,
    ) -> None:
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"language": "python"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="downgrade-event", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        log = tmp_path / "events-downgrade-event.jsonl"
        events = events_of(log, "decision.arg_downgraded")
        assert len(events) == 1
        data = events[0]["data"]
        assert data["tool_name"] == "execute_code"
        assert data["missing_params"] == ["code"]
        assert data["supplied_args"] == {"language": "python"}
        assert data["reason"] == "missing_required_params"
        assert data["parse_path"] == "structured+arg_downgrade_wait"
        assert "execute_code" in data["explanation"]

    @pytest.mark.asyncio
    async def test_no_event_when_the_call_was_usable(self, tmp_path: Path) -> None:
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="downgrade-none", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        log = tmp_path / "events-downgrade-none.jsonl"
        assert events_of(log, "decision.arg_downgraded") == []

    @pytest.mark.asyncio
    async def test_the_tick_event_keeps_the_chosen_tool(
        self, tmp_path: Path,
    ) -> None:
        """`tool_name` is null on a downgraded WAIT — this is where it lives."""
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="downgrade-tick", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        ticks = events_of(tmp_path / "events-downgrade-tick.jsonl", "consciousness.tick")
        decision = ticks[-1]["data"]["decision"]
        assert decision["tool_name"] is None
        assert decision["arg_downgrade"]["tool_name"] == "execute_code"

    @pytest.mark.asyncio
    async def test_analyze_counts_downgrades(self, tmp_path: Path) -> None:
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="downgrade-analysis", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        report = analyze_file(tmp_path / "events-downgrade-analysis.jsonl")
        assert report.decisions.arg_downgraded == 1
        assert report.decisions.arg_downgraded_by_tool == {"execute_code": 1}

    def test_analyze_counts_downgrades_in_older_logs(self, tmp_path: Path) -> None:
        """The suffix predates the event: pre-Phase-C runs still measure."""
        log = tmp_path / "old.jsonl"
        log.write_text("\n".join(json.dumps(line) for line in [
            {
                "timestamp": "2026-01-01T00:00:00+00:00",
                "event_type": "consciousness.tick",
                "data": {
                    "tick_number": 1, "action": "wait",
                    "parse_path": "structured+arg_downgrade_wait",
                    "decision": {"action_type": "wait", "tool_name": None},
                },
                "state_after": {"timestamp": 1.0},
            },
        ]) + "\n")

        report = analyze_file(log)
        assert report.decisions.arg_downgraded == 1
        assert report.decisions.arg_downgraded_by_tool == {}


# ── F4: the rate limiter is visible ──────────────────────────────────────────


class TestWithheldActionRecord:
    """What the limiter refused, stated in the entity's own terms."""

    def test_explanation_names_the_action_and_the_next_slot(self) -> None:
        text = WithheldAction(
            tool_name="web_search", tick_number=41, seconds_until_slot=214.0,
            actions_in_window=60, max_actions=60, window_seconds=3600.0,
        ).explain()

        assert "web_search" in text
        assert "rate limit" in text
        assert "214s" in text
        assert "60/60" in text
        assert "did not choose to rest" in text

    def test_explanation_avoids_the_failure_vocabulary(self) -> None:
        """The loop grades outcomes by these words; a rate limit is neither."""
        text = WithheldAction(tool_name="shell").explain().lower()
        assert "error" not in text
        assert "failed" not in text


class TestRateLimitIsVisibleToTheEntity:
    """Done when (b): the perception summary names the rate limit."""

    def limited_loop(self, tmp_path: Path, name: str) -> ConsciousnessLoop:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name=name, llm=llm, config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        return loop

    @pytest.mark.asyncio
    async def test_the_next_perception_names_the_limit(self, tmp_path: Path) -> None:
        loop = self.limited_loop(tmp_path, "withheld-perception")
        await loop.tick()
        assert loop._last_decision.parse_path == RATE_LIMITED_REST_PATH

        perception = await loop._perceive(1.0)
        assert "RATE LIMIT" in perception.summary
        assert "execute_code" in perception.summary
        assert "did not choose to rest" in perception.summary

    @pytest.mark.asyncio
    async def test_an_unbraked_run_says_nothing_about_it(
        self, tmp_path: Path,
    ) -> None:
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="withheld-absent", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        perception = await loop._perceive(1.0)
        assert "RATE LIMIT" not in perception.summary
        assert loop._last_withheld_action is None

    @pytest.mark.asyncio
    async def test_the_action_result_is_not_entering_rest_mode(
        self, tmp_path: Path,
    ) -> None:
        """The string F4 is about: a withheld action read back as chosen rest."""
        loop = self.limited_loop(tmp_path, "withheld-result")
        await loop.tick()

        assert loop._last_action_result != "Entered rest mode"
        assert "execute_code" in loop._last_action_result
        assert "rate limit" in loop._last_action_result

    @pytest.mark.asyncio
    async def test_a_chosen_rest_still_reads_as_chosen_rest(
        self, tmp_path: Path,
    ) -> None:
        """Nothing about ordinary resting changed."""
        llm = ScriptedLLM([{"action_type": "rest", "reasoning": "winding down"}])
        loop = build_loop(tmp_path, name="chosen-rest", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_decision.action_type == ActionType.REST
        assert loop._last_action_result == "Entered rest mode"

    @pytest.mark.asyncio
    async def test_working_memory_records_the_withholding(
        self, tmp_path: Path,
    ) -> None:
        """Working memory re-enters the prompt; a lie there compounds."""
        loop = self.limited_loop(tmp_path, "withheld-wm")
        await loop.tick()

        items = loop._working_memory.get_context_strings(10)
        assert any("[Withheld]" in item and "execute_code" in item for item in items)
        assert not any("Entering rest mode" in item for item in items)

    @pytest.mark.asyncio
    async def test_the_decision_prompt_says_so_too(self, tmp_path: Path) -> None:
        loop = self.limited_loop(tmp_path, "withheld-prompt")
        await loop.tick()

        context = loop._build_cognitive_context([])
        text = PromptBuilder().build_decision_prompt(
            context, thought="now what",
            available_tools=[{"name": "execute_code", "description": "run"}],
        )[-1].content

        assert "WITHHELD" in text
        assert "execute_code" in text
        # The same paragraph must not also arrive as "WHAT JUST HAPPENED":
        # the withheld note IS that outcome, and saying it twice under two
        # headings teaches the model that the headings mean nothing.
        assert text.count(loop._last_withheld_action.explain()) == 1
        assert "WHAT JUST HAPPENED" not in text

    @pytest.mark.asyncio
    async def test_the_outcome_is_attributed_to_rest_not_the_last_tool(
        self, tmp_path: Path,
    ) -> None:
        """"WHAT JUST HAPPENED" used to blame whichever tool ran last."""
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=1)
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="withheld-attrib", llm=llm, config=config)

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()  # spends the only action
        assert loop._last_tool_name == "execute_code"

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()  # braked
        assert loop._last_decision.parse_path == RATE_LIMITED_REST_PATH
        assert loop._last_tool_name == "rest"

    @pytest.mark.asyncio
    async def test_existing_events_and_provenance_are_unchanged(
        self, tmp_path: Path,
    ) -> None:
        """Hard Constraint 5: the mechanism's record did not move."""
        loop = self.limited_loop(tmp_path, "withheld-events")
        await loop.tick()

        limited = events_of(tmp_path / "events-withheld-events.jsonl", "safety.rate_limited")
        assert len(limited) == 1
        data = limited[0]["data"]
        assert data["reason"] == "max_actions_per_window"
        assert data["suppressed_tool"] == "execute_code"
        assert data["suppressed_parse_path"] == "structured"

        report = analyze_file(tmp_path / "events-withheld-events.jsonl")
        assert report.decisions.rate_limited == 1
        assert report.safety.rate_limit_events == 1
        assert report.safety.suppressed_tools == {"execute_code": 1}

    @pytest.mark.asyncio
    async def test_the_note_clears_once_the_entity_acts_again(
        self, tmp_path: Path,
    ) -> None:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=1)
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="withheld-clear", llm=llm, config=config)

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()  # spends the budget
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()  # braked
        assert loop._last_withheld_action is not None

        loop.rate_limiter.load([])  # the window rolls over
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_withheld_action is None
        perception = await loop._perceive(1.0)
        assert "RATE LIMIT" not in perception.summary


class TestWithheldRestAppraisal:
    """Done when (c): withheld and chosen rest do not feel the same."""

    def test_valence_shift_differs(self) -> None:
        chosen = appraise_action_outcome(
            action_type="rest", tool_name=None, success=True,
            result_text="Entered rest mode",
        )
        withheld = appraise_action_outcome(
            action_type="rest", tool_name=None, success=True,
            result_text="Your chosen action was NOT performed",
            withheld=True,
        )

        assert withheld.valence_shift != chosen.valence_shift
        assert withheld.valence_shift < 0
        assert chosen.valence_shift == 0.0

    def test_it_is_frustration_not_grief(self) -> None:
        """Being braked is an obstacle, not a loss, and not the entity's fault."""
        withheld = appraise_action_outcome(
            action_type="rest", tool_name=None, success=True, withheld=True,
        )

        assert withheld.anger_trigger > 0
        assert withheld.sadness_trigger == 0.0
        assert withheld.dominance_shift < 0
        assert withheld.contentment_trigger == 0.0

    def test_it_is_milder_than_a_tool_failure(self) -> None:
        failure = appraise_action_outcome(
            action_type="tool_use", tool_name="shell", success=False,
        )
        withheld = appraise_action_outcome(
            action_type="rest", tool_name=None, success=True, withheld=True,
        )

        assert abs(withheld.valence_shift) < abs(failure.valence_shift)

    def test_the_default_is_unchanged(self) -> None:
        """Every existing caller passes no `withheld` and must be unaffected."""
        assert appraise_action_outcome("rest", None, True).valence_shift == 0.0
        assert appraise_action_outcome("tool_use", "shell", True).valence_shift == 0.2

    @pytest.mark.asyncio
    async def test_the_loop_appraises_a_withheld_rest_as_withheld(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import prometheus.core.consciousness as consciousness_module

        seen: list[bool] = []
        real = consciousness_module.appraise_action_outcome

        def spy(*args: Any, **kwargs: Any):
            seen.append(bool(kwargs.get("withheld")))
            return real(*args, **kwargs)

        monkeypatch.setattr(consciousness_module, "appraise_action_outcome", spy)

        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="appraise-withheld", llm=llm, config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert seen == [True]

    @pytest.mark.asyncio
    async def test_the_loop_appraises_a_chosen_rest_as_chosen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import prometheus.core.consciousness as consciousness_module

        seen: list[bool] = []
        real = consciousness_module.appraise_action_outcome

        def spy(*args: Any, **kwargs: Any):
            seen.append(bool(kwargs.get("withheld")))
            return real(*args, **kwargs)

        monkeypatch.setattr(consciousness_module, "appraise_action_outcome", spy)

        llm = ScriptedLLM([{"action_type": "rest", "reasoning": "winding down"}])
        loop = build_loop(tmp_path, name="appraise-chosen", llm=llm)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert seen == [False]

    @pytest.mark.asyncio
    async def test_the_brake_still_does_not_poison_goal_valence(
        self, tmp_path: Path,
    ) -> None:
        """Phase 5's call stands: the operator's brake is not the goal's fault.

        The entity now feels the brake; the goal it was serving still must not
        be penalised for it, or a rate-limited night would pause healthy goals.
        """
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        loop = build_loop(tmp_path, name="withheld-valence", llm=llm, config=config)
        goal = Goal(title="Run the script", motivation={"curiosity": 1.0})
        loop.goal_system.store.save(goal)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_decision.parse_path == RATE_LIMITED_REST_PATH
        assert loop.goal_system.store.get(goal.id).valence_history == []


# ── Continuity: the corrections survive a restart ────────────────────────────


class TestFeedbackSurvivesARestart:
    """A correction owed to the entity is not cancelled by a reboot."""

    @pytest.mark.asyncio
    async def test_a_pending_downgrade_is_restored(self, tmp_path: Path) -> None:
        store = SelfStateStore(str(tmp_path / "state.json"))
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {}, "reasoning": "run it",
        }])
        first = build_loop(tmp_path, name="restart-a", llm=llm)
        first._drives.get_drive("curiosity").set_value(0.95)
        await first.tick()
        first._self_state_store = store
        assert await first.snapshot_self_state(reason="manual")

        second = build_loop(tmp_path, name="restart-b", llm=ScriptedLLM([]))
        second._self_state_store = store
        assert await second.restore_self_state()

        assert second._last_arg_downgrade is not None
        assert second._last_arg_downgrade.tool_name == "execute_code"
        assert second._build_cognitive_context([])["arg_downgrade_note"]

    @pytest.mark.asyncio
    async def test_a_pending_withholding_is_restored(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        store = SelfStateStore(str(tmp_path / "state-w.json"))
        llm = ScriptedLLM([{
            "action_type": "tool_use", "tool_name": "execute_code",
            "tool_args": {"code": "print(1)"}, "reasoning": "run it",
        }])
        first = build_loop(tmp_path, name="restart-w1", llm=llm, config=config)
        first._drives.get_drive("curiosity").set_value(0.95)
        await first.tick()
        first._self_state_store = store
        assert await first.snapshot_self_state(reason="manual")

        second = build_loop(tmp_path, name="restart-w2", llm=ScriptedLLM([]))
        second._self_state_store = store
        assert await second.restore_self_state()

        assert second._last_withheld_action is not None
        assert second._last_withheld_action.tool_name == "execute_code"
        assert second._build_cognitive_context([])["withheld_action_note"]

    def test_older_snapshots_restore_without_the_fields(self) -> None:
        """Phase-1..B snapshots carry neither field and must still load."""
        snapshot = LoopSnapshot.model_validate({
            "ticks_since_action": 2,
            "last_action_result": "Error: something",
            "last_tool_name": "shell",
        })

        assert snapshot.last_arg_downgrade is None
        assert snapshot.last_withheld_action is None
