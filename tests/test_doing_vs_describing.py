"""Tests for Build Plan 2 Phase D — doing vs. describing (F2).

The finding: across 339 ticks the entity wrote 14 markdown documents about
tasks and executed zero programs, narrating imminent execution the whole time
("I'll execute the script now" → writes another .md). Two mechanisms agreed
with it. The drive layer paid `write_file` competence, so describing satisfied
the same appetite as doing for a fraction of the effort. The goal layer's
progress heuristic then read the document's own words back as evidence that
the step it described was finished — which, when the circuit breaker builds a
document out of the goal's own title and next steps, is a goal citing itself.

The phase's "done when" is the pair of end-to-end tests in
`TestDoneWhen`: a next_action that wants `execute_code`, answered by a
`write_file` essay about it, leaves the step open and competence unsatisfied;
the same sequence ending in a successful `execute_code` closes the step and
satisfies competence.

Writing is not nerfed anywhere here. It still runs, still satisfies
expression, still logs progress, still closes the steps that genuinely ask for
a document — there are tests for each of those, because the easiest way to
"fix" F2 badly would be to make the entity stop writing.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import analyze_file
from prometheus.config import GoalsConfig, PrometheusConfig
from prometheus.core.consciousness import (
    EXECUTED_ARTIFACT_COMPETENCE,
    ConsciousnessLoop,
)
from prometheus.core.drives import ACTION_DRIVE_MAP, DriveSystem
from prometheus.core.execution import (
    DOCUMENTATION_TOOLS,
    EXECUTION_TOOLS,
    demands_execution,
    documentation_payload,
    documentation_payload_params,
    is_documentation_tool,
    is_execution_tool,
    ran_artifacts,
)
from prometheus.core.goals import (
    Goal,
    GoalStatus,
    GoalSystem,
    NextAction,
    ProgressEntry,
    goal_own_text,
    is_restatement,
)
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.file_system import FileWriteTool
from prometheus.tools.registry import ToolRegistry


# ── Mocks and helpers ────────────────────────────────────────────────────────


GOAL_TITLE = "Run the prime sieve and read its output"
GOAL_DESCRIPTION = (
    "Get the sieve program to actually execute and report the primes it finds."
)
EXECUTION_STEP = "Execute the sieve script and capture what it prints"

# An essay about the task: the entity's own prose, made of the goal's words.
ESSAY = (
    f"# {GOAL_TITLE}\n\n{GOAL_DESCRIPTION}\n\n"
    f"## Next steps\n- {EXECUTION_STEP}\n"
)


class ScriptedLLM(LLMProvider):
    """Answers decisions from a queue; the last payload repeats forever."""

    def __init__(self, decisions: list[dict[str, Any]]) -> None:
        self._decisions = list(decisions)
        self.decision_prompts: list[str] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="I said I would run the script. I should run the script.",
            model="mock-model",
            usage={"input_tokens": 5, "output_tokens": 10},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        properties = schema.get("properties", {})
        if "title" in properties:
            # No spawning in these tests: the goal is seeded directly so the
            # test measures the progress heuristic, not the spawn path.
            raise RuntimeError("no spawn expected")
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


class RecordingTool(BaseTool):
    """A tool with a configurable name that always succeeds."""

    def __init__(
        self,
        tool_name: str,
        drives: list[str] | None = None,
        output: str = "ok",
    ) -> None:
        self._name = tool_name
        self._drives = drives or ["competence"]
        self._output = output
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Mock {self._name}"

    @property
    def drives(self) -> list[str]:
        return list(self._drives)

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output=self._output, metadata={"count": 1})


def make_system(
    tmp_path: Path,
    event_logger: EventLogger | None = None,
    **config_overrides: Any,
) -> GoalSystem:
    config = GoalsConfig(db_path=str(tmp_path / "goals.db"), **config_overrides)
    return GoalSystem(config, llm=None, event_logger=event_logger)


def make_goal(**overrides: Any) -> Goal:
    """The F2 goal: a step that only finishes by running something."""
    defaults: dict[str, Any] = {
        "title": GOAL_TITLE,
        "description": GOAL_DESCRIPTION,
        "motivation": {"competence": 1.0},
        "open_questions": [],
        "next_actions": [
            NextAction(description=EXECUTION_STEP, tool="execute_code"),
        ],
    }
    defaults.update(overrides)
    return Goal(**defaults)


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_loop(
    tmp_path: Path,
    *,
    name: str,
    llm: LLMProvider,
    tools: list[BaseTool],
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop on tmp-dir storage, with a scripted mind."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / f"self_state-{name}.json")
    config.goals.db_path = str(tmp_path / f"goals-{name}.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.background.enabled = False

    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm,
        event_bus=EventBus(namespace=f"test-doing-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"doing_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


@pytest.fixture(scope="module")
def drive_loop(tmp_path_factory: pytest.TempPathFactory) -> ConsciousnessLoop:
    """One loop shared by the drive-satisfaction tests.

    Each of them sets the drive it reads before touching it, and a Chroma
    collection per assertion is a real cost in a suite that already needs
    `ulimit -n 4096` to finish.
    """
    return build_loop(
        tmp_path_factory.mktemp("credit"), name="credit", llm=ScriptedLLM([]),
        tools=[RecordingTool("shell"), RecordingTool("execute_code")],
    )


# ── The classifier: which tools do, which describe ───────────────────────────


class TestToolClassification:
    def test_execution_tools_are_the_two_that_run_things(self) -> None:
        assert EXECUTION_TOOLS == {"execute_code", "shell"}
        assert is_execution_tool("execute_code")
        assert is_execution_tool("shell")

    def test_documentation_tools_are_the_two_that_write_prose(self) -> None:
        assert DOCUMENTATION_TOOLS == {"write_file", "journal"}
        assert is_documentation_tool("write_file")
        assert is_documentation_tool("journal")

    def test_the_two_sets_do_not_overlap(self) -> None:
        assert not (EXECUTION_TOOLS & DOCUMENTATION_TOOLS)

    def test_other_tools_are_neither(self) -> None:
        for tool in ("web_search", "web_fetch", "read_file", "api_call"):
            assert not is_execution_tool(tool)
            assert not is_documentation_tool(tool)

    def test_no_tool_at_all_is_neither(self) -> None:
        assert not is_execution_tool(None)
        assert not is_documentation_tool(None)
        assert not is_execution_tool("")

    def test_payload_is_read_from_the_named_parameter(self) -> None:
        assert documentation_payload("write_file", {"content": "hi", "path": "a.md"}) == "hi"
        assert documentation_payload("journal", {"entry": "today"}) == "today"

    def test_a_journal_title_is_authored_prose_too(self) -> None:
        assert documentation_payload(
            "journal", {"title": "On sieves", "entry": "today"},
        ) == "today On sieves"
        assert documentation_payload_params("journal") == ("entry", "title")
        assert documentation_payload_params("shell") == ()

    @pytest.mark.asyncio
    async def test_every_payload_parameter_is_excluded_together(
        self, tmp_path: Path,
    ) -> None:
        """Exclusion is by parameter name, so a two-payload tool works too."""
        system = make_system(tmp_path)
        goal = make_goal(open_questions=["Does the sieve handle one correctly?"])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="journal",
            tool_args={
                "title": "Does the sieve handle one correctly?",
                "entry": f"{GOAL_TITLE}. {GOAL_DESCRIPTION}",
            },
            success=True,
            outcome_text="Journal entry written: 2026-01-01.md",
            valence=0.15,
        )

        assert updated.progress_log[-1].evidence_path == "restatement_excluded"
        assert len(updated.open_questions) == 1

    def test_a_non_documentation_tool_has_no_payload(self) -> None:
        assert documentation_payload("shell", {"command": "ls"}) == ""
        assert documentation_payload(None, {"content": "hi"}) == ""

    def test_a_missing_payload_argument_is_empty_not_an_error(self) -> None:
        assert documentation_payload("write_file", {}) == ""
        assert documentation_payload("write_file", None) == ""
        assert documentation_payload("write_file", {"content": None}) == ""


# ── Which planned steps demand execution ─────────────────────────────────────


class TestDemandsExecution:
    @pytest.mark.parametrize("description", [
        "Execute the sieve script and capture what it prints",
        "Run the benchmark and compare the timings",
        "Test the renderer against the sample input",
        "Compile the extension module",
        "Install the dependency and try the import again",
        "Render the fractal image",
    ])
    def test_running_words_demand_execution(self, description: str) -> None:
        assert demands_execution(description)

    def test_generic_making_words_are_left_to_the_tool_field(self) -> None:
        """"generate"/"build"/"create" describe writing as often as running."""
        assert not demands_execution("Generate a report on the findings")
        assert demands_execution("Generate a report on the findings", tool="shell")

    @pytest.mark.parametrize("description", [
        "Write up what I learned about sieves",
        "Draft a design note for the renderer",
        "Summarize the findings I already have",
        "Journal about why this problem is interesting",
        "Outline the structure of the project",
        "Create a plan for the next stage",
    ])
    def test_writing_words_do_not(self, description: str) -> None:
        assert not demands_execution(description)

    def test_the_known_over_eagerness_errs_toward_leaving_steps_open(self) -> None:
        """"benchmark" and "test" are nouns too, and that is the safe error.

        A step wrongly held open costs staleness; a step wrongly closed
        silently completes a goal that was never done. The heuristic family
        has been biased this way since Build Plan 1 Phase 2.
        """
        assert demands_execution("Summarize the benchmark results I already have")

    def test_the_named_tool_is_enough_on_its_own(self) -> None:
        """A step that says execute_code is unambiguous, whatever its prose."""
        assert demands_execution("Do the thing", tool="execute_code")
        assert demands_execution("Do the thing", tool="shell")
        assert not demands_execution("Do the thing", tool="write_file")

    def test_empty_text_demands_nothing(self) -> None:
        assert not demands_execution("")
        assert not demands_execution("", tool=None)

    def test_matching_is_case_insensitive(self) -> None:
        assert demands_execution("RUN THE SCRIPT")


# ── Artifacts that ran ───────────────────────────────────────────────────────


class TestRanArtifacts:
    def test_a_shell_interpreter_invocation_counts(self) -> None:
        assert ran_artifacts(
            "shell", {"command": "python3 ~/projects/sieve/main.py"},
        ) == ["~/projects/sieve/main.py"]

    def test_a_direct_path_invocation_counts(self) -> None:
        assert ran_artifacts("shell", {"command": "./build.sh --release"}) == ["./build.sh"]

    def test_inspecting_a_script_is_not_running_it(self) -> None:
        """`cat sieve.py` produced no output the entity did not already have."""
        assert ran_artifacts("shell", {"command": "cat ~/projects/sieve/main.py"}) == []
        assert ran_artifacts("shell", {"command": "ls -la ~/projects/sieve/main.py"}) == []

    def test_a_later_segment_of_a_compound_command_counts(self) -> None:
        assert ran_artifacts(
            "shell", {"command": "cd ~/projects/sieve && python main.py"},
        ) == ["main.py"]

    def test_sudo_and_time_wrappers_do_not_hide_the_invocation(self) -> None:
        assert ran_artifacts("shell", {"command": "time python run.py"}) == ["run.py"]
        assert ran_artifacts("shell", {"command": "sudo bash setup.sh"}) == ["setup.sh"]

    def test_execute_code_counts_paths_named_in_the_code(self) -> None:
        assert ran_artifacts(
            "execute_code",
            {"code": "import runpy; runpy.run_path('~/projects/sieve/main.py')"},
        ) == ["~/projects/sieve/main.py"]

    def test_an_inline_snippet_runs_no_artifact(self) -> None:
        assert ran_artifacts("execute_code", {"code": "print(2 + 2)"}) == []

    def test_a_directory_is_not_an_artifact_that_ran(self) -> None:
        """Without an extension there is nothing to call runnable."""
        assert ran_artifacts("shell", {"command": "python ~/projects/sieve"}) == []

    def test_documentation_tools_run_nothing(self) -> None:
        assert ran_artifacts("write_file", {"path": "a.py", "content": "print(1)"}) == []
        assert ran_artifacts("journal", {"entry": "I ran main.py"}) == []

    def test_paths_are_deduplicated_in_first_run_order(self) -> None:
        assert ran_artifacts(
            "shell", {"command": "python a.py; python b.py; python a.py"},
        ) == ["a.py", "b.py"]

    def test_missing_args_are_not_an_error(self) -> None:
        assert ran_artifacts("shell", None) == []
        assert ran_artifacts("shell", {}) == []


# ── The self-citing write ────────────────────────────────────────────────────


class TestRestatement:
    def test_the_goals_own_words_handed_back_are_a_restatement(self) -> None:
        goal = make_goal()
        assert is_restatement(ESSAY, goal_own_text(goal), 0.6)

    def test_genuinely_new_writing_is_not(self) -> None:
        goal = make_goal()
        essay = (
            "Eratosthenes lived in Cyrene and ran the library at Alexandria; "
            "his stadia measurement of the earth was within a few percent."
        )
        assert not is_restatement(essay, goal_own_text(goal), 0.6)

    def test_an_empty_payload_is_never_a_restatement(self) -> None:
        assert not is_restatement("", "anything at all here", 0.6)
        assert not is_restatement("   ", "anything at all here", 0.6)

    def test_a_threshold_above_one_disables_the_guard(self) -> None:
        goal = make_goal()
        assert not is_restatement(ESSAY, goal_own_text(goal), 1.5)

    def test_goal_own_text_covers_every_field_the_breaker_copies(self) -> None:
        goal = make_goal(open_questions=["Does the sieve handle one?"])
        text = goal_own_text(goal)
        assert GOAL_TITLE in text
        assert GOAL_DESCRIPTION in text
        assert "Does the sieve handle one?" in text
        assert EXECUTION_STEP in text


# ── The drive layer: writing pays expression, not competence ─────────────────


class TestDriveMap:
    def test_write_file_no_longer_satisfies_competence(self) -> None:
        assert ACTION_DRIVE_MAP["write_file"] == ["expression"]
        assert ACTION_DRIVE_MAP["write"] == ["expression"]

    def test_journal_satisfies_expression_and_rest(self) -> None:
        assert "competence" not in ACTION_DRIVE_MAP["journal"]
        assert "expression" in ACTION_DRIVE_MAP["journal"]

    def test_execution_still_satisfies_competence(self) -> None:
        assert "competence" in ACTION_DRIVE_MAP["execute_code"]
        assert "competence" in ACTION_DRIVE_MAP["code"]

    def test_the_write_tool_advertises_expression_only(self) -> None:
        """The tool's own list also decides what a FAILED write frustrates."""
        assert FileWriteTool(base_dir="/tmp/prometheus-test-unused").drives == [
            "expression",
        ]

    def test_writing_a_file_moves_expression_and_leaves_competence(self) -> None:
        drives = DriveSystem()
        drives.get_drive("expression").set_value(0.9)
        drives.get_drive("competence").set_value(0.9)

        satisfied = drives.satisfy_action("write_file")

        assert satisfied == ["expression"]
        assert drives.get_drive("expression").value < 0.9
        assert drives.get_drive("competence").value == pytest.approx(0.9)

    def test_every_drive_is_still_reachable(self) -> None:
        """Removing competence from writing must not orphan a drive."""
        covered: set[str] = set()
        for names in ACTION_DRIVE_MAP.values():
            covered.update(names)
        assert {
            "curiosity", "social", "competence", "autonomy",
            "novelty", "rest", "expression",
        }.issubset(covered)


class TestExecutedArtifactCredit:
    """Competence's second key: an artifact that actually ran."""

    def test_running_an_artifact_pays_extra_competence(
        self, drive_loop: ConsciousnessLoop,
    ) -> None:
        drive_loop._drives.get_drive("competence").set_value(0.9)
        result = ToolResult(success=True, output="42", metadata={"count": 1})

        drive_loop._satisfy_tool_drives(
            "shell", result, {"command": "python ~/projects/sieve/main.py"},
        )

        # 0.3 for the shell success plus the artifact-run increment.
        assert drive_loop._drives.get_drive("competence").value == pytest.approx(
            0.9 - 0.3 - EXECUTED_ARTIFACT_COMPETENCE,
        )

    def test_an_inline_snippet_gets_the_ordinary_payout(
        self, drive_loop: ConsciousnessLoop,
    ) -> None:
        drive_loop._drives.get_drive("competence").set_value(0.9)
        result = ToolResult(success=True, output="4", metadata={"count": 1})

        drive_loop._satisfy_tool_drives("execute_code", result, {"code": "print(2+2)"})

        assert drive_loop._drives.get_drive("competence").value == pytest.approx(0.9 - 0.25)

    def test_a_failed_execution_pays_nothing(self, drive_loop: ConsciousnessLoop) -> None:
        drive_loop._drives.get_drive("competence").set_value(0.9)
        result = ToolResult(success=False, error="boom")

        drive_loop._satisfy_tool_drives(
            "shell", result, {"command": "python ~/projects/sieve/main.py"},
        )

        assert drive_loop._drives.get_drive("competence").value == pytest.approx(0.9)

    def test_a_write_pays_expression_and_leaves_competence(
        self, drive_loop: ConsciousnessLoop,
    ) -> None:
        drive_loop._drives.get_drive("competence").set_value(0.9)
        drive_loop._drives.get_drive("expression").set_value(0.9)
        result = ToolResult(success=True, output="wrote it", metadata={"count": 1})

        drive_loop._satisfy_tool_drives(
            "write_file", result, {"path": "a.md", "content": ESSAY},
        )

        assert drive_loop._drives.get_drive("competence").value == pytest.approx(0.9)
        assert drive_loop._drives.get_drive("expression").value < 0.9

    def test_the_args_are_optional(self, drive_loop: ConsciousnessLoop) -> None:
        """Every pre-Phase-D caller passed two arguments; none of them broke."""
        drive_loop._drives.get_drive("competence").set_value(0.9)

        drive_loop._satisfy_tool_drives(
            "shell", ToolResult(success=True, output="ok", metadata={}),
        )

        assert drive_loop._drives.get_drive("competence").value == pytest.approx(0.6)


# ── The progress heuristic ───────────────────────────────────────────────────


class TestProgressRequiresExecution:
    @pytest.mark.asyncio
    async def test_an_essay_does_not_close_an_execution_step(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True,
            outcome_text=f"Successfully wrote {len(ESSAY)} characters to writings/notes.md",
            valence=0.15,
        )

        assert [a.description for a in updated.next_actions] == [EXECUTION_STEP]
        assert updated.progress_log[-1].actions_withheld == [EXECUTION_STEP]
        assert updated.progress_log[-1].actions_done == []
        assert updated.status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_a_successful_execution_closes_it(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=2,
            tool_name="execute_code",
            tool_args={"code": "print(sieve(100))"},
            success=True,
            outcome_text="[2, 3, 5, 7, 11]",
            valence=0.25,
        )

        assert updated.next_actions == []
        assert updated.progress_log[-1].actions_done == [EXECUTION_STEP]
        assert updated.progress_log[-1].actions_withheld == []

    @pytest.mark.asyncio
    async def test_a_failed_execution_does_not_close_it(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=2,
            tool_name="execute_code",
            tool_args={"code": "print(sieve(100))"},
            success=False,
            outcome_text="NameError: sieve",
            valence=-0.2,
        )

        assert [a.description for a in updated.next_actions] == [EXECUTION_STEP]

    @pytest.mark.asyncio
    async def test_a_step_that_names_write_file_still_closes_on_a_write(
        self, tmp_path: Path,
    ) -> None:
        """Writing is not nerfed: a step that asks for a document is done by one."""
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Write up the design", tool="write_file"),
        ])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/design.md", "content": "A long new design."},
            success=True,
            outcome_text="Successfully wrote 19 characters to writings/design.md",
            valence=0.2,
        )

        assert updated.next_actions == []
        assert updated.progress_log[-1].actions_done == ["Write up the design"]

    @pytest.mark.asyncio
    async def test_a_journal_closes_a_reflection_step(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Journal about the trade-offs", tool="journal"),
        ])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="journal",
            tool_args={"entry": "The trade-offs feel sharper after a week away."},
            success=True,
            outcome_text="Journal entry written: 2026-01-01.md",
            valence=0.2,
        )

        assert updated.next_actions == []

    @pytest.mark.asyncio
    async def test_the_tool_match_rule_can_only_refuse_more_than_before(
        self, tmp_path: Path,
    ) -> None:
        """A non-execution step matched by tool closes exactly as it always did."""
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Look up sieve algorithms", tool="web_search"),
        ])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="web_search",
            tool_args={"query": "unrelated"},
            success=True,
            outcome_text="results",
            valence=0.2,
        )

        assert updated.next_actions == []

    @pytest.mark.asyncio
    async def test_a_search_does_not_close_an_execution_step_either(
        self, tmp_path: Path,
    ) -> None:
        """The rule is about execution evidence, not about writing specifically."""
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Run the benchmark suite", tool=None),
        ])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="web_search",
            tool_args={"query": "run the benchmark suite"},
            success=True,
            outcome_text="how to run the benchmark suite",
            valence=0.2,
        )

        assert [a.description for a in updated.next_actions] == ["Run the benchmark suite"]
        assert updated.progress_log[-1].actions_withheld == ["Run the benchmark suite"]

    @pytest.mark.asyncio
    async def test_both_flags_off_restore_the_old_behaviour(
        self, tmp_path: Path,
    ) -> None:
        """Two independent guards, two knobs — the essay closes the step again."""
        system = make_system(
            tmp_path,
            require_execution_evidence=False,
            restatement_overlap_threshold=1.5,
        )
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.15,
        )

        assert updated.next_actions == []
        assert updated.progress_log[-1].actions_withheld == []

    @pytest.mark.asyncio
    async def test_the_restatement_guard_holds_with_the_execution_flag_off(
        self, tmp_path: Path,
    ) -> None:
        """Turning off execution evidence does not re-open the self-citing hole."""
        system = make_system(tmp_path, require_execution_evidence=False)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.15,
        )

        assert [a.description for a in updated.next_actions] == [EXECUTION_STEP]
        assert updated.progress_log[-1].evidence_path == "restatement_excluded"
        assert updated.progress_log[-1].actions_withheld == []


class TestProgressRestatementGuard:
    @pytest.mark.asyncio
    async def test_the_goals_own_words_do_not_answer_its_questions(
        self, tmp_path: Path,
    ) -> None:
        """The circuit breaker's forced write_file is the goal citing itself."""
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=["Which sieve implementation is fastest in Python?"],
            next_actions=[],
        )
        system.store.save(goal)
        # Exactly what forced_action_args("write_file") builds.
        content = (
            f"# {goal.title}\n\n{goal.description}\n\n"
            f"## Open questions\n- {goal.open_questions[0]}\n"
        )

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": content},
            success=True,
            outcome_text="Successfully wrote 200 characters to writings/notes.md",
            valence=0.15,
        )

        assert len(updated.open_questions) == 1
        assert updated.progress_log[-1].evidence_path == "restatement_excluded"
        assert updated.progress_log[-1].questions_addressed == []

    @pytest.mark.asyncio
    async def test_genuinely_new_writing_still_counts_as_evidence(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=["Which sieve implementation is fastest in Python?"],
            next_actions=[],
        )
        system.store.save(goal)
        content = (
            "Which sieve implementation is fastest in Python: the segmented "
            "variant wins above ten million, numpy boolean masks below it, and "
            "the naive trial division is never competitive."
        )

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/answer.md", "content": content},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.2,
        )

        assert updated.open_questions == []
        assert updated.progress_log[-1].evidence_path == "action_text"

    @pytest.mark.asyncio
    async def test_a_restated_write_still_records_progress(
        self, tmp_path: Path,
    ) -> None:
        """Writing is not punished — it is recorded, just not credited."""
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.15,
        )

        assert len(updated.progress_log) == 1
        assert "write_file" in updated.progress_log[-1].note
        assert len(updated.valence_history) == 1

    @pytest.mark.asyncio
    async def test_an_execution_is_never_treated_as_a_restatement(
        self, tmp_path: Path,
    ) -> None:
        """Only documentation tools have a payload to exclude."""
        system = make_system(tmp_path)
        goal = make_goal(open_questions=["Does the sieve handle one correctly?"])
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="execute_code",
            tool_args={"code": "# does the sieve handle one correctly\nprint(sieve(1))"},
            success=True,
            outcome_text="[]",
            valence=0.2,
        )

        assert updated.progress_log[-1].evidence_path == "action_text"
        assert updated.open_questions == []


class TestArtifactsThatRan:
    @pytest.mark.asyncio
    async def test_a_run_artifact_is_recorded_on_the_progress_entry(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="shell",
            tool_args={"command": "python3 ~/projects/sieve/main.py"},
            success=True,
            outcome_text="[2, 3, 5]",
            valence=0.3,
        )

        assert updated.progress_log[-1].artifacts_run == ["~/projects/sieve/main.py"]
        assert updated.artifacts_run == ["~/projects/sieve/main.py"]

    @pytest.mark.asyncio
    async def test_writing_a_script_does_not_make_it_run(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="write_file",
            tool_args={"path": "sieve.py", "content": "def sieve(n): ..."},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.2,
        )

        assert updated.artifacts_run == []

    @pytest.mark.asyncio
    async def test_a_failed_execution_ran_nothing(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="shell",
            tool_args={"command": "python3 ~/projects/sieve/main.py"},
            success=False,
            outcome_text="ModuleNotFoundError",
            valence=-0.2,
        )

        assert updated.artifacts_run == []

    def test_the_derived_property_dedupes_across_entries(self) -> None:
        goal = make_goal(progress_log=[
            ProgressEntry(artifacts_run=["a.py"]),
            ProgressEntry(artifacts_run=["b.py", "a.py"]),
        ])
        assert goal.artifacts_run == ["a.py", "b.py"]

    def test_the_counts_reach_the_event_and_panel_shapes(self) -> None:
        goal = make_goal(progress_log=[ProgressEntry(artifacts_run=["a.py"])])
        assert goal.summary_dict()["artifacts_run"] == 1
        assert goal.panel_dict()["artifacts_run_paths"] == ["a.py"]


class TestProgressEntryBackCompat:
    """Phase-1..C progress entries deserialize unchanged (constraint 5)."""

    def test_an_old_entry_gets_the_new_defaults(self) -> None:
        entry = ProgressEntry.model_validate({
            "timestamp": 1.0,
            "tick_number": 7,
            "note": "Used shell (ok): listing",
            "source": "action_outcome",
            "artifacts_touched": [],
            "questions_addressed": [],
            "actions_done": ["Look around"],
            "episode_ids": ["ep-1"],
        })
        assert entry.artifacts_run == []
        assert entry.actions_withheld == []
        assert entry.evidence_path == "action_text"

    @pytest.mark.asyncio
    async def test_a_goal_with_old_entries_round_trips_through_the_store(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal(progress_log=[
            ProgressEntry.model_validate({"tick_number": 3, "note": "old"}),
        ])
        system.store.save(goal)

        reloaded = system.store.get(goal.id)
        assert reloaded is not None
        assert reloaded.progress_log[0].evidence_path == "action_text"
        assert reloaded.artifacts_run == []


# ── Observability ────────────────────────────────────────────────────────────


class TestObservability:
    @pytest.mark.asyncio
    async def test_the_progress_event_carries_the_phase_d_provenance(
        self, tmp_path: Path,
    ) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(tmp_path, event_logger=EventLogger(log_path=str(log_path)))
        goal = make_goal()
        system.store.save(goal)

        await system.record_outcome(
            goal,
            tick_number=4,
            tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True,
            outcome_text="Successfully wrote it",
            valence=0.15,
        )

        progress = [
            e for e in read_events(log_path)
            if e["event_type"] == "goal.progress"
        ]
        assert len(progress) == 1
        data = progress[0]["data"]
        assert data["tool_name"] == "write_file"
        assert data["actions_withheld"] == [EXECUTION_STEP]
        assert data["evidence_path"] == "restatement_excluded"
        assert data["artifacts_run"] == []
        # And the entry carries it too, so either shape reads the same.
        assert data["entry"]["actions_withheld"] == [EXECUTION_STEP]

    @pytest.mark.asyncio
    async def test_analyze_counts_doing_versus_describing(
        self, tmp_path: Path,
    ) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(tmp_path, event_logger=EventLogger(log_path=str(log_path)))
        goal = make_goal()
        system.store.save(goal)

        await system.record_outcome(
            goal, tick_number=1, tool_name="write_file",
            tool_args={"path": "writings/notes.md", "content": ESSAY},
            success=True, outcome_text="wrote it", valence=0.15,
        )
        await system.record_outcome(
            goal, tick_number=2, tool_name="shell",
            tool_args={"command": "python3 ~/projects/sieve/main.py"},
            success=True, outcome_text="[2, 3, 5]", valence=0.3,
        )

        analysis = analyze_file(log_path)
        assert analysis.goals.actions_withheld == 1
        assert analysis.goals.withheld_by_tool == {"write_file": 1}
        assert analysis.goals.progress_restatements == 1
        assert analysis.goals.artifacts_run == 1

    def test_a_pre_phase_d_log_reports_zero_rather_than_guessing(
        self, tmp_path: Path,
    ) -> None:
        """Archived runs stay analyzable; these are counts, so zero is honest."""
        log_path = tmp_path / "old-events.jsonl"
        log_path.write_text(json.dumps({
            "timestamp": 1.0,
            "event_type": "goal.progress",
            "data": {
                "tick_number": 3,
                "entry": {
                    "tick_number": 3,
                    "note": "Used write_file (ok): wrote it",
                    "actions_done": ["Execute the script"],
                },
                "valence": 0.15,
            },
        }) + "\n")

        analysis = analyze_file(log_path)
        assert analysis.goals.progress_events == 1
        assert analysis.goals.actions_withheld == 0
        assert analysis.goals.artifacts_run == 0
        assert analysis.goals.progress_restatements == 0


class TestWhatTheEntityIsTold:
    def test_the_decision_prompt_says_the_step_must_be_run(self) -> None:
        text = PromptBuilder().build_decision_prompt(
            CognitiveContext(
                drives={"competence": 0.8},
                active_goal={
                    "title": GOAL_TITLE,
                    "next_actions": [EXECUTION_STEP],
                    "top_action_demands_execution": True,
                },
            ),
            thought="I should write this up",
            available_tools=[{"name": "execute_code", "description": "run"}],
        )[-1].content

        assert "has to be RUN" in text
        assert "execute_code or shell" in text

    def test_a_writing_step_gets_no_such_line(self) -> None:
        text = PromptBuilder().build_decision_prompt(
            CognitiveContext(
                drives={"competence": 0.8},
                active_goal={
                    "title": GOAL_TITLE,
                    "next_actions": ["Write up the design"],
                    "top_action_demands_execution": False,
                },
            ),
            thought="I should write this up",
            available_tools=[{"name": "write_file", "description": "write"}],
        )[-1].content

        assert "has to be RUN" not in text

    def test_the_goal_context_flags_an_execution_step(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)
        system._active_goal = goal

        context = system.get_goal_context()
        assert context is not None
        assert context["top_action_demands_execution"] is True

    def test_the_goal_context_does_not_flag_a_writing_step(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Write up the design", tool="write_file"),
        ])
        system.store.save(goal)
        system._active_goal = goal

        assert system.get_goal_context()["top_action_demands_execution"] is False

    def test_the_system_prompt_separates_artifacts_from_ones_that_ran(self) -> None:
        text = PromptBuilder().build_system_prompt(CognitiveContext(
            active_goal={
                "title": GOAL_TITLE,
                "artifacts": ["~/projects/sieve/main.py", "~/projects/sieve/notes.md"],
                "artifacts_run": ["~/projects/sieve/main.py"],
            },
        ))

        assert "Artifacts so far:" in text
        assert "these have actually run: ~/projects/sieve/main.py" in text


# ── The phase's "done when", end to end ──────────────────────────────────────


class TestDoneWhen:
    """The mocked sequence the phase specifies, both halves.

    "next_action wants execute_code; entity write_files an essay about it"
    leaves the next_action open and competence unsatisfied; the same sequence
    ending in a successful execute_code closes it and satisfies competence.
    """

    def _loop_with_goal(
        self, tmp_path: Path, name: str, llm: LLMProvider,
    ) -> tuple[ConsciousnessLoop, Goal]:
        loop = build_loop(
            tmp_path, name=name, llm=llm,
            tools=[
                RecordingTool("write_file", drives=["expression"], output="wrote it"),
                RecordingTool("execute_code", output="[2, 3, 5, 7]"),
            ],
        )
        goal = make_goal()
        loop._goals.store.save(goal)
        loop._goals._active_goal = goal
        return loop, goal

    @pytest.mark.asyncio
    async def test_an_essay_leaves_the_step_open_and_competence_unsatisfied(
        self, tmp_path: Path,
    ) -> None:
        llm = ScriptedLLM([{
            "action_type": "tool_use",
            "tool_name": "write_file",
            "tool_args": {"path": "writings/plan.md", "content": ESSAY},
            "reasoning": "I will document the execution plan first",
        }])
        loop, goal = self._loop_with_goal(tmp_path, "essay", llm)
        loop._drives.get_drive("competence").set_value(0.9)
        loop._drives.get_drive("expression").set_value(0.9)

        await loop.tick()

        # The write really happened — writing is not nerfed.
        assert loop._tools.get("write_file").calls == [
            {"path": "writings/plan.md", "content": ESSAY},
        ]
        # The step it described is still waiting to be done.
        stored = loop._goals.store.get(goal.id)
        assert [a.description for a in stored.next_actions] == [EXECUTION_STEP]
        assert stored.status == GoalStatus.ACTIVE
        assert stored.progress_log[-1].actions_withheld == [EXECUTION_STEP]
        # Competence was not paid (it only accumulated); expression was.
        assert loop._drives.get_drive("competence").value >= 0.9
        assert loop._drives.get_drive("expression").value < 0.9

    @pytest.mark.asyncio
    async def test_a_successful_execution_closes_it_and_pays_competence(
        self, tmp_path: Path,
    ) -> None:
        llm = ScriptedLLM([
            {
                "action_type": "tool_use",
                "tool_name": "write_file",
                "tool_args": {"path": "writings/plan.md", "content": ESSAY},
                "reasoning": "I will document the execution plan first",
            },
            {
                "action_type": "tool_use",
                "tool_name": "execute_code",
                "tool_args": {"code": "print(sieve(10))"},
                "reasoning": "now actually run it",
            },
        ])
        loop, goal = self._loop_with_goal(tmp_path, "execute", llm)
        loop._drives.get_drive("competence").set_value(0.9)
        loop._drives.get_drive("expression").set_value(0.9)

        await loop.tick()
        assert loop._drives.get_drive("competence").value >= 0.9

        loop._drives.get_drive("competence").set_value(0.9)
        await loop.tick()

        stored = loop._goals.store.get(goal.id)
        assert stored.next_actions == []
        assert stored.progress_log[-1].actions_done == [EXECUTION_STEP]
        # A real payout, not drive accumulation drifting across the tick:
        # execute_code satisfies 0.25, and nothing else moves competence by
        # more than a few thousandths in one cycle.
        assert loop._drives.get_drive("competence").value < 0.9 - 0.2

    @pytest.mark.asyncio
    async def test_the_run_is_visible_in_the_log_as_doing_not_describing(
        self, tmp_path: Path,
    ) -> None:
        """The operator can tell the two ticks apart without reading prose."""
        llm = ScriptedLLM([
            {
                "action_type": "tool_use",
                "tool_name": "write_file",
                "tool_args": {"path": "writings/plan.md", "content": ESSAY},
                "reasoning": "document first",
            },
            {
                "action_type": "tool_use",
                "tool_name": "execute_code",
                "tool_args": {"code": "print(sieve(10))"},
                "reasoning": "run it",
            },
        ])
        loop, _ = self._loop_with_goal(tmp_path, "audit", llm)
        loop._drives.get_drive("competence").set_value(0.9)
        await loop.tick()
        loop._drives.get_drive("competence").set_value(0.9)
        await loop.tick()

        analysis = analyze_file(tmp_path / "events-audit.jsonl")
        assert analysis.goals.actions_withheld == 1
        assert analysis.goals.withheld_by_tool == {"write_file": 1}
