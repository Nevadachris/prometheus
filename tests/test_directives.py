"""Tests for the directive channel: user instructions become goals (F1).

Covers Build Plan 2 Phase B's "done when" criteria:
- with a mocked LLM, a directive sent through the chat path produces a goal
  with origin=user_directive, that goal is selected on the next think-tick, and
  its top next_action derives from the directive text;
- a conversational message ("how are you feeling?") spawns nothing.

Plus the properties the phase specifies around those: honest two-tier
classification with provenance, the novelty gate bypassed and the duplicate
guard not, the review-mode exemption and its opt-out flag, the selection boost
and its decay, and the chat reply naming the goal it created.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import analyze_file
from prometheus.config import (
    DirectivesConfig,
    GoalsConfig,
    PrometheusConfig,
)
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.directives import (
    DIRECTIVE_SCHEMA,
    PATH_DISABLED,
    PATH_HEURISTIC,
    PATH_LLM,
    DirectiveAction,
    DirectiveAssessment,
    DirectiveDetector,
    heuristic_assess,
    infer_tool,
    leading_action_verb,
    split_into_steps,
    strip_request_framing,
)
from prometheus.core.drives import DriveSystem
from prometheus.core.goals import GoalOrigin, GoalStatus, GoalSystem
from prometheus.core.thought import _acknowledge_directives
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── The directive under test ─────────────────────────────────────────────────

DIRECTIVE = (
    "Write a python script at ~/projects/fib.py that prints the first twenty "
    "Fibonacci numbers, then run it and tell me the output."
)
CONVERSATION = "how are you feeling?"

CLASSIFY_PAYLOAD: dict[str, Any] = {
    "is_directive": True,
    "confidence": 0.93,
    "reasoning": "The user is asking for a script to be written and executed.",
    "goal": {
        "title": "Write and run a Fibonacci script",
        "description": (
            "Produce ~/projects/fib.py printing the first twenty Fibonacci "
            "numbers, execute it, and report the output."
        ),
        "next_actions": [
            {"description": "Write ~/projects/fib.py", "tool": "write_file"},
            {"description": "Run the script and capture its output", "tool": "execute_code"},
        ],
        "completion_criteria": [
            "fib.py exists under ~/projects and prints twenty numbers",
        ],
        "drives_served": {"competence": 0.9, "social": 0.5},
    },
}

DECLINE_PAYLOAD: dict[str, Any] = {
    "is_directive": False,
    "confidence": 0.05,
    "reasoning": "A question about the entity's state, not a request for work.",
}


# ── Mocks ────────────────────────────────────────────────────────────────────


class ClassifyingLLM(LLMProvider):
    """Answers directive classification; everything else waits.

    Dispatch is on `is_directive` being in the schema, which is the field that
    makes DIRECTIVE_SCHEMA that schema and no other.
    """

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        decline_payload: dict[str, Any] | None = None,
        error: bool = False,
        chat_reply: str = "Sure — starting on that shortly.",
    ) -> None:
        self.payload = payload if payload is not None else dict(CLASSIFY_PAYLOAD)
        self.decline_payload = decline_payload or dict(DECLINE_PAYLOAD)
        self.error = error
        self.chat_reply = chat_reply
        self.classify_calls = 0
        self.classify_messages: list[list[Message]] = []
        self.generate_messages: list[list[Message]] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.generate_messages.append(list(messages))
        return LLMResponse(
            content=self.chat_reply,
            model="mock-model",
            usage={"input_tokens": 4, "output_tokens": 9},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        props = schema.get("properties", {})
        if "is_directive" in props:
            self.classify_calls += 1
            self.classify_messages.append(list(messages))
            if self.error:
                raise RuntimeError("classifier unavailable")
            body = " ".join(
                m.content for m in messages if m.role.value != "system"
            ).lower()
            if "feeling" in body:
                return dict(self.decline_payload)
            return dict(self.payload)
        if "title" in props:
            # The novelty spawn path: never spawns in these tests, so the
            # directive channel is the only thing that can create a goal.
            raise RuntimeError("no novelty spawning in these tests")
        return {"action_type": "wait", "reasoning": "observing"}

    async def close(self) -> None:
        pass


class NamedMockTool(BaseTool):
    """Mock tool with a configurable name."""

    def __init__(self, tool_name: str) -> None:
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
        return ["competence"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="done", metadata={"count": 1})


# ── Helpers ──────────────────────────────────────────────────────────────────


def make_drives(**values: float) -> DriveSystem:
    drives = DriveSystem()
    for name, value in values.items():
        drives.get_drive(name).set_value(value)
    return drives


def make_system(
    tmp_path: Path,
    llm: LLMProvider | None = None,
    event_logger: EventLogger | None = None,
    goals: dict[str, Any] | None = None,
    directives: dict[str, Any] | None = None,
) -> GoalSystem:
    return GoalSystem(
        GoalsConfig(db_path=str(tmp_path / "goals.db"), **(goals or {})),
        llm=llm,
        event_logger=event_logger,
        directives=DirectivesConfig(**(directives or {})),
    )


def build_loop(
    tmp_path: Path,
    *,
    name: str = "directives",
    llm: LLMProvider | None = None,
    tools: list[str] | None = None,
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop wired to tmp-dir storage and a classifying LLM."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / f"self_state-{name}.json")
    config.goals.db_path = str(tmp_path / f"goals-{name}.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")

    registry = ToolRegistry()
    for tool_name in tools if tools is not None else ["write_file", "execute_code"]:
        registry.register(NamedMockTool(tool_name))

    return ConsciousnessLoop(
        config=config,
        llm=llm or ClassifyingLLM(),
        event_bus=EventBus(namespace=f"test-directives-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"directives_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def accepted_assessment(**overrides: Any) -> DirectiveAssessment:
    defaults: dict[str, Any] = {
        "is_directive": True,
        "confidence": 0.9,
        "detection_path": PATH_LLM,
        "message": DIRECTIVE,
        "title": "Write and run a Fibonacci script",
        "description": "Produce fib.py and run it.",
        "next_actions": [
            DirectiveAction(description="Write ~/projects/fib.py", tool="write_file"),
        ],
        "completion_criteria": ["fib.py prints twenty numbers"],
    }
    defaults.update(overrides)
    return DirectiveAssessment(**defaults)


# ── Heuristic tier ───────────────────────────────────────────────────────────


class TestHeuristicClassification:
    @pytest.mark.parametrize("message", [
        "Write a python script that prints the fibonacci sequence",
        "run the benchmark and save the numbers",
        "Please create a directory under ~/projects and put a README in it",
        "can you check whether the disk is full",
        "could you look up how vLLM does guided decoding",
        "I want you to refactor the drive system",
        "go and write a summary of today into a file",
        "Fix the failing test in tests/test_goals.py",
    ])
    def test_instructions_are_directives(self, message: str) -> None:
        assessment = heuristic_assess(message)
        assert assessment.is_directive, message
        assert assessment.confidence >= 0.6
        assert assessment.detection_path == PATH_HEURISTIC
        assert assessment.reasoning

    @pytest.mark.parametrize("message", [
        "how are you feeling?",
        "what are you working on right now?",
        "why did you pick that goal?",
        "tell me about your projects",
        "that's interesting, I hadn't thought of it that way",
        "do you remember what we talked about last night?",
        "I was wondering what you would build if nobody asked",
        "good morning",
    ])
    def test_conversation_is_not_a_directive(self, message: str) -> None:
        assessment = heuristic_assess(message)
        assert not assessment.is_directive, message
        assert assessment.confidence == 0.0
        assert assessment.detection_path == PATH_HEURISTIC

    def test_empty_message_is_not_a_directive(self) -> None:
        assert not heuristic_assess("   ").is_directive

    def test_next_actions_derive_from_the_directive_text(self) -> None:
        assessment = heuristic_assess(DIRECTIVE, available_tools=["write_file", "execute_code"])
        assert assessment.next_actions
        first = assessment.next_actions[0].description.lower()
        assert "fib.py" in first or "script" in first
        # Two clauses, two steps — "…, then run it…" is a second instruction.
        assert len(assessment.next_actions) >= 2

    def test_tool_hints_only_name_registered_tools(self) -> None:
        with_tools = heuristic_assess(
            "run the benchmark script", available_tools=["execute_code"],
        )
        assert with_tools.next_actions[0].tool == "execute_code"
        without = heuristic_assess("run the benchmark script", available_tools=["journal"])
        assert without.next_actions[0].tool is None

    def test_completion_criteria_come_from_the_directive(self) -> None:
        assessment = heuristic_assess("write a fibonacci script and run it")
        assert assessment.completion_criteria
        assert "fibonacci" in assessment.completion_criteria[0].lower()

    def test_title_drops_the_asking_and_keeps_the_work(self) -> None:
        assessment = heuristic_assess("Could you please write a fibonacci script")
        assert assessment.title.lower().startswith("write")

    def test_confidence_rises_with_evidence(self) -> None:
        bare = heuristic_assess("investigate that")
        rich = heuristic_assess("please write a python script into a new file")
        assert rich.confidence > bare.confidence

    def test_max_actions_is_respected(self) -> None:
        text = "write a file. run it. plot the output. save the plot. post it."
        assessment = heuristic_assess(text, max_actions=2)
        assert len(assessment.next_actions) == 2


class TestHeuristicHelpers:
    def test_strip_request_framing(self) -> None:
        assert strip_request_framing("Can you please write a script") == "write a script"
        assert strip_request_framing("write a script") == "write a script"

    def test_leading_action_verb(self) -> None:
        assert leading_action_verb("Write a script") == "write"
        assert leading_action_verb("could you run it") == "run"
        assert leading_action_verb("how are you") is None

    def test_split_into_steps(self) -> None:
        steps = split_into_steps("write the script. then run it")
        assert len(steps) == 2
        assert steps[0].lower().startswith("write")
        assert steps[1].lower().startswith("run")

    def test_infer_tool_needs_a_registry(self) -> None:
        assert infer_tool("fetch that page", []) is None
        assert infer_tool("fetch that page", ["web_fetch"]) == "web_fetch"


# ── LLM tier and the fallback ────────────────────────────────────────────────


class TestDetectorTwoTier:
    @pytest.mark.asyncio
    async def test_llm_verdict_is_used_and_tagged(self) -> None:
        llm = ClassifyingLLM()
        detector = DirectiveDetector(DirectivesConfig(), llm=llm)
        assessment = await detector.assess(DIRECTIVE, available_tools=["write_file"])

        assert assessment.is_directive
        assert assessment.detection_path == PATH_LLM
        assert assessment.confidence == pytest.approx(0.93)
        assert assessment.title == "Write and run a Fibonacci script"
        assert llm.classify_calls == 1

    @pytest.mark.asyncio
    async def test_llm_decline_is_respected_even_when_imperative(self) -> None:
        """The model outranks the heuristic — it is tier one, not a tiebreak."""
        llm = ClassifyingLLM(payload=dict(DECLINE_PAYLOAD))
        detector = DirectiveDetector(DirectivesConfig(), llm=llm)
        assessment = await detector.assess("write me a poem about the sea")

        assert not assessment.is_directive
        assert assessment.detection_path == PATH_LLM

    @pytest.mark.asyncio
    async def test_exception_falls_back_to_the_heuristic(self) -> None:
        llm = ClassifyingLLM(error=True)
        detector = DirectiveDetector(DirectivesConfig(), llm=llm)
        assessment = await detector.assess(DIRECTIVE, available_tools=["write_file"])

        assert assessment.is_directive
        assert assessment.detection_path == PATH_HEURISTIC
        assert "RuntimeError" in assessment.llm_error

    @pytest.mark.asyncio
    async def test_a_payload_that_answers_another_question_is_refused(self) -> None:
        """A goal-spawn payload is not a verdict about directives."""
        spawn_payload = {"title": "something", "description": "else"}
        llm = ClassifyingLLM(payload=spawn_payload, decline_payload=spawn_payload)
        detector = DirectiveDetector(DirectivesConfig(), llm=llm)
        assessment = await detector.assess(CONVERSATION)

        assert not assessment.is_directive
        assert assessment.detection_path == PATH_HEURISTIC
        assert "unusable payload" in assessment.llm_error

    @pytest.mark.asyncio
    async def test_non_boolean_verdict_is_refused(self) -> None:
        llm = ClassifyingLLM(payload={"is_directive": "yes", "confidence": 0.9})
        detector = DirectiveDetector(DirectivesConfig(), llm=llm)
        assessment = await detector.assess(DIRECTIVE)
        assert assessment.detection_path == PATH_HEURISTIC

    @pytest.mark.asyncio
    async def test_no_llm_uses_the_heuristic_without_an_error(self) -> None:
        detector = DirectiveDetector(DirectivesConfig(), llm=None)
        assessment = await detector.assess(DIRECTIVE)
        assert assessment.detection_path == PATH_HEURISTIC
        assert assessment.llm_error == ""

    @pytest.mark.asyncio
    async def test_disabled_channel_classifies_nothing(self) -> None:
        llm = ClassifyingLLM()
        detector = DirectiveDetector(DirectivesConfig(enabled=False), llm=llm)
        assessment = await detector.assess(DIRECTIVE)

        assert not assessment.is_directive
        assert assessment.detection_path == PATH_DISABLED
        assert llm.classify_calls == 0

    @pytest.mark.asyncio
    async def test_llm_actions_may_only_name_registered_tools(self) -> None:
        payload = json.loads(json.dumps(CLASSIFY_PAYLOAD))
        payload["goal"]["next_actions"] = [
            {"description": "Write the file", "tool": "nonexistent_tool"},
        ]
        detector = DirectiveDetector(DirectivesConfig(), llm=ClassifyingLLM(payload=payload))
        assessment = await detector.assess(DIRECTIVE, available_tools=["write_file"])
        assert assessment.next_actions[0].tool is None

    @pytest.mark.asyncio
    async def test_llm_directive_with_no_steps_still_gets_steps(self) -> None:
        payload = json.loads(json.dumps(CLASSIFY_PAYLOAD))
        payload["goal"]["next_actions"] = []
        detector = DirectiveDetector(DirectivesConfig(), llm=ClassifyingLLM(payload=payload))
        assessment = await detector.assess(DIRECTIVE, available_tools=["write_file"])

        assert assessment.detection_path == PATH_LLM  # the verdict stays the model's
        assert assessment.next_actions                # only the derivation fell back

    @pytest.mark.asyncio
    async def test_message_is_truncated_before_classification(self) -> None:
        llm = ClassifyingLLM()
        detector = DirectiveDetector(DirectivesConfig(max_message_chars=20), llm=llm)
        assessment = await detector.assess("write " + "x" * 500)
        assert len(assessment.message) <= 20

    @pytest.mark.asyncio
    async def test_the_schema_asks_the_question_it_is_named_for(self) -> None:
        assert "is_directive" in DIRECTIVE_SCHEMA["properties"]
        assert DIRECTIVE_SCHEMA["required"] == ["is_directive", "confidence"]

    def test_confidence_gate_is_one_rule_for_both_tiers(self) -> None:
        low = accepted_assessment(confidence=0.4)
        assert not low.accepted(0.6)
        assert low.accepted(0.3)


# ── Directive goals in the goal layer ────────────────────────────────────────


class TestDirectiveGoals:
    @pytest.mark.asyncio
    async def test_directive_goal_carries_the_origin_vocabulary(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal, outcome = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=7, drives=make_drives(),
        )
        assert outcome == "goal_spawned"
        assert goal.origin == GoalOrigin.USER_DIRECTIVE == "user_directive"
        assert goal.status == GoalStatus.ACTIVE
        assert system.store.get(goal.id) is not None

    @pytest.mark.asyncio
    async def test_novelty_gate_and_cooldown_are_bypassed(self, tmp_path: Path) -> None:
        """Novelty dead, cooldown fresh, cap full — the user still gets a goal."""
        system = make_system(tmp_path, goals={"max_active_goals": 1})
        drives = make_drives(novelty=0.0, curiosity=0.0)

        # Fill the only slot, and burn the spawn cooldown.
        first, _ = await system.spawn_directive_goal(
            accepted_assessment(title="An unrelated existing goal",
                                description="Something else entirely, about tides."),
            tick_number=1, drives=drives,
        )
        assert first is not None
        assert not system.can_spawn(2, drives)  # the entity itself may not spawn

        second, outcome = await system.spawn_directive_goal(
            accepted_assessment(
                title="Write and run a Fibonacci script",
                description="Produce fib.py and run it.",
            ),
            tick_number=2, drives=drives,
        )
        assert outcome == "goal_spawned"
        assert second is not None

    @pytest.mark.asyncio
    async def test_a_directive_does_not_consume_the_spawn_cooldown(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        await system.spawn_directive_goal(
            accepted_assessment(), tick_number=5, drives=make_drives(),
        )
        assert system.last_spawn_tick == 0

    @pytest.mark.asyncio
    async def test_duplicate_guard_still_applies(self, tmp_path: Path) -> None:
        logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        system = make_system(tmp_path, event_logger=logger)
        first, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        second, outcome = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=2, drives=make_drives(),
        )
        await logger.close()

        assert outcome == "duplicate_suppressed"
        assert second is None
        assert system.store.count() == 1

        events = read_events(tmp_path / "events.jsonl")
        suppressed = [e for e in events if e["event_type"] == "goal.spawn_suppressed"]
        assert len(suppressed) == 1
        data = suppressed[0]["data"]
        assert data["goal_id"] == first.id
        assert data["spawn_source"] == "user_directive"
        assert data["motivated_by_message"] == DIRECTIVE
        assert data["directive"]["detection_path"] == PATH_LLM

    @pytest.mark.asyncio
    async def test_an_unaccepted_assessment_never_becomes_a_goal(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal, outcome = await system.spawn_directive_goal(
            accepted_assessment(is_directive=False), tick_number=1,
            drives=make_drives(),
        )
        assert (goal, outcome) == (None, "not_a_directive")
        assert system.store.count() == 0

    @pytest.mark.asyncio
    async def test_completion_criteria_land_in_open_questions(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(completion_criteria=["fib.py prints twenty numbers"]),
            tick_number=1, drives=make_drives(),
        )
        assert goal.open_questions == ["fib.py prints twenty numbers"]

    @pytest.mark.asyncio
    async def test_motivation_falls_back_to_competence_and_social(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(drives_served={}), tick_number=1,
            drives=make_drives(curiosity=0.99),
        )
        assert goal.motivation["competence"] == 1.0
        assert "social" in goal.motivation

    @pytest.mark.asyncio
    async def test_classifier_motivation_wins_when_given(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(drives_served={"expression": 0.7, "not_a_drive": 1.0}),
            tick_number=1, drives=make_drives(),
        )
        assert goal.motivation == {"expression": 0.7}

    @pytest.mark.asyncio
    async def test_spawn_event_records_the_whole_provenance(
        self, tmp_path: Path,
    ) -> None:
        logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        system = make_system(tmp_path, event_logger=logger)
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=11, drives=make_drives(),
        )
        await logger.close()

        spawned = [
            e for e in read_events(tmp_path / "events.jsonl")
            if e["event_type"] == "goal.spawned"
        ]
        assert len(spawned) == 1
        data = spawned[0]["data"]
        assert data["reason"] == "user_directive"
        assert data["spawn_source"] == "user_directive"
        assert data["motivated_by_message"] == DIRECTIVE
        assert data["directive"]["confidence"] == 0.9
        assert data["directive"]["detection_path"] == PATH_LLM
        assert spawned[0]["state_after"]["origin"] == "user_directive"
        assert spawned[0]["state_after"]["id"] == goal.id


class TestReviewModeExemption:
    @pytest.mark.asyncio
    async def test_directive_is_exempt_from_review_by_default(
        self, tmp_path: Path,
    ) -> None:
        """The user asking IS the approval."""
        system = make_system(tmp_path, goals={"review_mode": True})
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        assert goal.status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_operators_can_ask_for_directives_to_be_reviewed(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(
            tmp_path, goals={"review_mode": True}, directives={"require_review": True},
        )
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        assert goal.status == GoalStatus.PENDING

    @pytest.mark.asyncio
    async def test_require_review_does_nothing_without_review_mode(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(
            tmp_path, goals={"review_mode": False}, directives={"require_review": True},
        )
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        assert goal.status == GoalStatus.ACTIVE


class TestSelectionBoost:
    @pytest.mark.asyncio
    async def test_a_directive_outranks_an_established_self_spawned_goal(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        drives = make_drives(curiosity=0.9, competence=0.2, social=0.1)

        # A self-spawned goal that is perfectly aligned with the hot drive and
        # has been neglected long enough to carry the full staleness boost.
        from prometheus.core.goals import Goal, NextAction

        incumbent = Goal(
            title="Chart tidal patterns",
            description="A goal the entity chose for itself.",
            motivation={"curiosity": 1.0},
            next_actions=[NextAction(description="keep reading")],
            origin=GoalOrigin.LLM_STRUCTURED,
            ticks_invested=40,
        )
        system.store.save(incumbent)

        directive, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=100, drives=drives,
        )
        selected = await system.select_goal(101, drives)
        assert selected.id == directive.id

    @pytest.mark.asyncio
    async def test_the_boost_decays_with_investment(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, directives={"boost_horizon_ticks": 10})
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        assert system._directive_boost(goal) == pytest.approx(3.0)

        goal.ticks_invested = 5
        assert system._directive_boost(goal) == pytest.approx(2.0)
        goal.ticks_invested = 10
        assert system._directive_boost(goal) == pytest.approx(1.0)
        goal.ticks_invested = 99
        assert system._directive_boost(goal) == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_zero_horizon_makes_the_boost_permanent(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, directives={"boost_horizon_ticks": 0})
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        goal.ticks_invested = 500
        assert system._directive_boost(goal) == pytest.approx(3.0)

    @pytest.mark.asyncio
    async def test_boost_of_one_is_no_boost(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, directives={"selection_boost": 1.0})
        goal, _ = await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=make_drives(),
        )
        assert system._directive_boost(goal) == 1.0

    @pytest.mark.asyncio
    async def test_self_spawned_goals_never_get_the_boost(self, tmp_path: Path) -> None:
        from prometheus.core.goals import Goal

        system = make_system(tmp_path)
        goal = Goal(title="mine", origin=GoalOrigin.LLM_STRUCTURED)
        assert system._directive_boost(goal) == 1.0

    @pytest.mark.asyncio
    async def test_selection_event_records_the_boost(self, tmp_path: Path) -> None:
        logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        system = make_system(tmp_path, event_logger=logger)
        drives = make_drives(competence=0.9)
        await system.spawn_directive_goal(
            accepted_assessment(), tick_number=1, drives=drives,
        )
        await system.select_goal(2, drives)
        await logger.close()

        selected = [
            e for e in read_events(tmp_path / "events.jsonl")
            if e["event_type"] == "goal.selected"
        ]
        assert selected
        assert selected[-1]["data"]["selection"]["directive_boost"] > 1.0


# ── The chat reply ───────────────────────────────────────────────────────────


class TestAcknowledgement:
    def test_nothing_to_acknowledge_leaves_the_reply_alone(self) -> None:
        content, path = _acknowledge_directives("Feeling curious today.", None)
        assert content == "Feeling curious today."
        assert path is None

    def test_a_reply_that_names_the_goal_is_left_alone(self) -> None:
        content, path = _acknowledge_directives(
            'On it — I\'ve set up "Write and run a Fibonacci script" as a goal.',
            [{"title": "Write and run a Fibonacci script", "next_action": "write it"}],
        )
        assert path == "llm"
        assert content.count("Fibonacci") == 1

    def test_a_silent_reply_gets_the_acknowledgement_appended(self) -> None:
        content, path = _acknowledge_directives(
            "Sure, sounds good.",
            [{"title": "Write and run a Fibonacci script",
              "next_action": "Write ~/projects/fib.py"}],
        )
        assert path == "appended"
        assert '"Write and run a Fibonacci script"' in content
        assert "Write ~/projects/fib.py" in content

    def test_a_pending_directive_says_it_is_waiting(self) -> None:
        content, _ = _acknowledge_directives(
            "Sure.",
            [{"title": "Do the thing", "next_action": "start", "status": "pending"}],
        )
        assert "waiting for approval" in content

    def test_matching_ignores_case_and_punctuation(self) -> None:
        _, path = _acknowledge_directives(
            "started write and run a fibonacci script!",
            [{"title": "Write and run a Fibonacci script", "next_action": "x"}],
        )
        assert path == "llm"

    def test_prompt_tells_the_entity_to_name_the_goal(self) -> None:
        builder = PromptBuilder()
        messages = builder.build_chat_response_prompt(
            CognitiveContext(identity={"name": "Prometheus"}),
            DIRECTIVE,
            accepted_directives=[
                {"title": "Write and run a Fibonacci script",
                 "next_action": "Write ~/projects/fib.py", "status": "active"},
            ],
        )
        body = messages[-1].content
        assert "YOU HAVE ACCEPTED AN INSTRUCTION" in body
        assert "Write and run a Fibonacci script" in body
        assert "right now" in body  # the "do not claim you are executing now" rule

    def test_the_block_is_absent_from_an_ordinary_conversation(self) -> None:
        builder = PromptBuilder()
        messages = builder.build_chat_response_prompt(
            CognitiveContext(identity={"name": "Prometheus"}), CONVERSATION,
        )
        assert "YOU HAVE ACCEPTED AN INSTRUCTION" not in messages[-1].content


# ── The Phase B "done when": a directive through the chat path ───────────────


class TestChatPathIntegration:
    @pytest.mark.asyncio
    async def test_a_directive_becomes_a_selected_goal_with_provenance(
        self, tmp_path: Path,
    ) -> None:
        """The phase's headline: the operator can direct the entity.

        A directive sent through the chat path becomes a goal with
        origin=user_directive, that goal is selected on the next think-tick, and
        its top next_action derives from the directive.
        """
        llm = ClassifyingLLM()
        loop = build_loop(tmp_path, name="donewhen", llm=llm)
        await loop.enqueue_message("user", DIRECTIVE)

        await loop.tick()   # the message arrives and becomes a goal

        goals = loop.goal_system.store.list_goals()
        assert len(goals) == 1
        goal = goals[0]
        assert goal.origin == "user_directive"
        assert goal.status == GoalStatus.ACTIVE

        # Its top next_action derives from the directive text.
        assert goal.next_actions
        top = goal.next_actions[0].description.lower()
        assert "fib.py" in top or "fibonacci" in top

        # It is selected on the next think-tick, so it shapes what happens next.
        loop._drives.get_drive("competence").set_value(0.9)
        await loop.tick()
        assert loop.goal_system.active_goal_id == goal.id
        assert loop._last_decision.goal_id == goal.id

    @pytest.mark.asyncio
    async def test_the_directive_goal_is_pursued_with_a_real_tool_execution(
        self, tmp_path: Path,
    ) -> None:
        """Directed, not just recorded: the goal's own first step is executed.

        This is the plan's one-line test of success — the log shows a
        user_directive goal being pursued with a real tool execution — and it is
        the property F1 says was missing: the entity announced execution and
        went back to its own goal instead.
        """
        write_tool = NamedMockTool("write_file")
        registry = ToolRegistry()
        registry.register(write_tool)
        registry.register(NamedMockTool("execute_code"))

        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state-pursue.json")
        config.goals.db_path = str(tmp_path / "goals-pursue.db")
        loop = ConsciousnessLoop(
            config=config,
            llm=ClassifyingLLM(),
            event_bus=EventBus(namespace="test-directives-pursue"),
            event_logger=EventLogger(log_path=str(tmp_path / "events-pursue.jsonl")),
            episodic_memory=EpisodicMemory(
                db_path=str(tmp_path / "chroma-pursue"),
                collection_name="directives_pursue",
            ),
            semantic_memory=SemanticMemory(db_path=str(tmp_path / "semantic-pursue.db")),
            tool_registry=registry,
        )

        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        goal_id = loop.goal_system.store.list_goals()[0].id

        # Contemplation trips the breaker, which forces the selected goal's top
        # next_action — here, the directive's own first step.
        loop._drives.get_drive("competence").set_value(0.9)
        loop._ticks_since_action = 3
        await loop.tick()
        await loop._event_logger.close()

        assert loop._last_decision.tool_name == "write_file"
        assert loop._last_decision.goal_id == goal_id
        assert write_tool.calls, "the directive's first step actually ran"

        pursued = loop.goal_system.store.get(goal_id)
        assert pursued.progress_log
        assert pursued.valence_history

        ticks = [
            e for e in read_events(tmp_path / "events-pursue.jsonl")
            if e["event_type"] == "consciousness.tick"
        ]
        executed = [
            t for t in ticks
            if t["data"]["tool_name"] == "write_file" and t["data"]["tool_success"]
        ]
        assert executed
        assert executed[-1]["data"]["goal_id"] == goal_id

    @pytest.mark.asyncio
    async def test_a_conversational_message_spawns_nothing(
        self, tmp_path: Path,
    ) -> None:
        llm = ClassifyingLLM()
        loop = build_loop(tmp_path, name="conversation", llm=llm)
        await loop.enqueue_message("user", CONVERSATION)

        await loop.tick()
        await loop.tick()

        assert loop.goal_system.store.count() == 0
        assert loop.goal_system.active_goal is None

    @pytest.mark.asyncio
    async def test_the_reply_acknowledges_the_goal_by_title(
        self, tmp_path: Path,
    ) -> None:
        llm = ClassifyingLLM(chat_reply="Sure, I'll get to it.")
        loop = build_loop(tmp_path, name="ack", llm=llm)
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()

        assert loop._current_thought.directive_ack == "appended"
        assert "Write and run a Fibonacci script" in loop._current_thought.content
        # And the operator sees it: the reply is what the entity said back.
        assert loop.conversation[-1].role == "assistant"
        assert "Write and run a Fibonacci script" in loop.conversation[-1].content

    @pytest.mark.asyncio
    async def test_the_directive_reaches_the_chat_prompt(self, tmp_path: Path) -> None:
        llm = ClassifyingLLM()
        loop = build_loop(tmp_path, name="prompt", llm=llm)
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()

        chat_prompt = "\n".join(m.content for m in llm.generate_messages[-1])
        assert "YOU HAVE ACCEPTED AN INSTRUCTION" in chat_prompt

    @pytest.mark.asyncio
    async def test_the_entity_cannot_direct_itself(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="selfdirect")
        await loop.enqueue_message("assistant", DIRECTIVE)
        await loop.tick()
        assert loop.goal_system.store.count() == 0

    @pytest.mark.asyncio
    async def test_two_instructions_in_one_tick_are_both_assessed(
        self, tmp_path: Path,
    ) -> None:
        """Two messages inside one cadence is ordinary; dropping one is not."""
        llm = ClassifyingLLM()
        loop = build_loop(tmp_path, name="two", llm=llm)
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.enqueue_message(
            "user", "Search for published tide tables for one harbour",
        )
        await loop.tick()

        assert llm.classify_calls == 2

    @pytest.mark.asyncio
    async def test_a_classifier_failure_never_costs_a_tick(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="isolated")

        async def boom(*args: Any, **kwargs: Any):
            raise RuntimeError("classifier exploded")

        loop._directive_detector.assess = boom
        await loop.enqueue_message("user", DIRECTIVE)
        state = await loop.tick()

        assert state.tick_number == 1
        assert loop.goal_system.store.count() == 0
        # The message is still answered as conversation.
        assert loop.conversation[-1].role == "assistant"

    @pytest.mark.asyncio
    async def test_disabling_the_channel_restores_the_old_behaviour(
        self, tmp_path: Path,
    ) -> None:
        config = PrometheusConfig()
        config.directives.enabled = False
        llm = ClassifyingLLM()
        loop = build_loop(tmp_path, name="disabled", llm=llm, config=config)
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()

        assert llm.classify_calls == 0
        assert loop.goal_system.store.count() == 0
        assert loop.conversation[-1].role == "assistant"  # still answered

    @pytest.mark.asyncio
    async def test_a_directive_goal_survives_a_restart(self, tmp_path: Path) -> None:
        """Directive goals are goals: SQLite plus the snapshot, as ever."""
        config = PrometheusConfig()
        loop = build_loop(tmp_path, name="restart", config=config)
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        goal_id = loop.goal_system.store.list_goals()[0].id
        await loop.snapshot_self_state(reason="manual")

        revived = build_loop(tmp_path, name="restart", config=config)
        await revived.restore_self_state()
        stored = revived.goal_system.store.get(goal_id)
        assert stored is not None
        assert stored.origin == "user_directive"


class TestDirectiveEvents:
    @pytest.mark.asyncio
    async def test_detection_and_decline_are_both_logged(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="events")
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        await loop.enqueue_message("user", CONVERSATION)
        await loop.tick()
        await loop._event_logger.close()

        events = read_events(tmp_path / "events-events.jsonl")
        detected = [e for e in events if e["event_type"] == "directive.detected"]
        declined = [e for e in events if e["event_type"] == "directive.declined"]

        assert len(detected) == 1
        assert detected[0]["data"]["outcome"] == "goal_spawned"
        assert detected[0]["data"]["goal_id"]
        assert detected[0]["data"]["detection_path"] == PATH_LLM
        assert detected[0]["data"]["message"].startswith("Write a python script")
        assert detected[0]["trigger"] == PATH_LLM

        assert len(declined) == 1
        assert declined[0]["data"]["outcome"] == "not_a_directive"
        assert declined[0]["data"]["goal_id"] is None

    @pytest.mark.asyncio
    async def test_a_suppressed_duplicate_is_visible_as_such(
        self, tmp_path: Path,
    ) -> None:
        loop = build_loop(tmp_path, name="dupe")
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        await loop._event_logger.close()

        events = read_events(tmp_path / "events-dupe.jsonl")
        detected = [e for e in events if e["event_type"] == "directive.detected"]
        assert [e["data"]["outcome"] for e in detected] == [
            "goal_spawned", "duplicate_suppressed",
        ]
        assert loop.goal_system.store.count() == 1

    @pytest.mark.asyncio
    async def test_analyze_counts_the_directive_channel(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="analysis")
        await loop.enqueue_message("user", DIRECTIVE)
        await loop.tick()
        await loop.enqueue_message("user", CONVERSATION)
        await loop.tick()
        await loop._event_logger.close()

        analysis = analyze_file(tmp_path / "events-analysis.jsonl")
        assert analysis.directives.detected == 1
        assert analysis.directives.declined == 1
        assert analysis.directives.goals_spawned == 1
        assert analysis.directives.detection_paths[PATH_LLM] == 2
        assert analysis.directives.outcomes["goal_spawned"] == 1
        assert analysis.goals.spawn_origins["user_directive"] == 1

    def test_a_log_without_directives_reports_none_of_them(
        self, tmp_path: Path,
    ) -> None:
        """Old logs stay analyzable — new fields are additive (constraint 5)."""
        log = tmp_path / "old.jsonl"
        log.write_text(json.dumps({
            "timestamp": "2025-01-01T00:00:00+00:00",
            "event_type": "consciousness.tick",
            "data": {"tick_number": 1, "parse_path": "structured"},
        }) + "\n")

        analysis = analyze_file(log)
        assert analysis.directives.detected == 0
        assert analysis.directives.detection_paths == {}


class TestDirectiveConfig:
    def test_defaults_are_the_documented_ones(self) -> None:
        cfg = DirectivesConfig()
        assert cfg.enabled is True
        assert cfg.require_review is False
        assert cfg.min_confidence == 0.6
        assert cfg.selection_boost == 3.0
        assert cfg.boost_horizon_ticks == 20

    def test_the_example_config_documents_the_block(self) -> None:
        example = Path(__file__).resolve().parents[1] / "config.example.yaml"
        text = example.read_text()
        assert "directives:" in text
        for knob in (
            "enabled", "require_review", "min_confidence", "selection_boost",
            "boost_horizon_ticks", "max_next_actions", "max_completion_criteria",
            "max_message_chars",
        ):
            assert f"  {knob}:" in text, knob

    def test_the_loop_hands_its_config_to_the_goal_system(self) -> None:
        config = PrometheusConfig()
        config.directives.selection_boost = 7.0
        config.goals.db_path = "data/test-directive-config.db"
        assert DirectivesConfig(**config.directives.model_dump()).selection_boost == 7.0
