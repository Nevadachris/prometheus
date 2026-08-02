"""Tests for the goal layer: model, store, system, and loop integration.

Covers Phase 2's "done when" criteria:
- a goal persists across restart, is selected on the next session's first
  think-tick, and its next_action is proposed (circuit breaker forces it);
- every decision in the JSONL log carries a goal_id;
- the forced-action rate is computable from logs (parse_path is recorded);
- the hardcoded "interesting projects to build" query is gone.
"""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from prometheus.config import GoalsConfig, PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.decision import ActionType
from prometheus.core.drives import DriveSystem
from prometheus.core.goals import (
    GOAL_SPAWN_SCHEMA,
    Goal,
    GoalStatus,
    GoalStore,
    GoalSystem,
    NextAction,
    ValenceEntry,
    compress_query,
    extract_project_artifacts,
    goal_similarity,
    text_similarity,
    word_overlap,
)
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── Mocks ────────────────────────────────────────────────────────────────────


SPAWN_PAYLOAD: dict[str, Any] = {
    "title": "Build a fractal art generator",
    "description": (
        "Create a small Python project that renders fractal images and "
        "iterate on it until the output is worth sharing."
    ),
    "open_questions": [
        "Which fractal algorithms render fastest in pure Python?",
    ],
    "next_actions": [
        {
            "description": "Search for fractal rendering algorithms in Python",
            "tool": "web_search",
        },
    ],
    "drives_served": {"curiosity": 0.8, "competence": 0.6, "novelty": 0.7},
}

# A goal that shares no content words with SPAWN_PAYLOAD — for tests that need
# a second, genuinely distinct object of wanting past the duplicate guard.
SECOND_SPAWN_PAYLOAD: dict[str, Any] = {
    "title": "Chart tidal patterns near the harbour",
    "description": (
        "Collect published tide tables for one harbour and plot how the daily "
        "highs drift across a lunar month."
    ),
    "open_questions": ["Where are historical tide tables published openly?"],
    "next_actions": [
        {"description": "Locate an open tide-table archive", "tool": "web_search"},
    ],
    "drives_served": {"curiosity": 0.7},
}


class GoalAwareLLM(LLMProvider):
    """Mock LLM that answers spawn schemas with a goal and decisions with wait."""

    def __init__(
        self,
        spawn_payload: dict[str, Any] | None = None,
        spawn_error: bool = False,
    ) -> None:
        self.spawn_payload = spawn_payload or dict(SPAWN_PAYLOAD)
        self.spawn_error = spawn_error
        self.spawn_calls = 0
        self.decision_messages: list[list[Message]] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=(
                "I keep circling back to building a small fractal art "
                "generator in my projects directory."
            ),
            model="mock-model",
            usage={"input_tokens": 5, "output_tokens": 15},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        if "title" in schema.get("properties", {}):
            self.spawn_calls += 1
            if self.spawn_error:
                raise RuntimeError("spawn model unavailable")
            return dict(self.spawn_payload)
        self.decision_messages.append(messages)
        return {"action_type": "wait", "reasoning": "observing"}

    async def close(self) -> None:
        pass


class NamedMockTool(BaseTool):
    """Mock tool with a configurable name for registry-dependent tests."""

    def __init__(self, tool_name: str = "web_search", succeed: bool = True) -> None:
        self._name = tool_name
        self._succeed = succeed
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Mock {self._name}"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "novelty"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        if self._succeed:
            return ToolResult(
                success=True, output="Found 3 results", metadata={"count": 3},
            )
        return ToolResult(success=False, output="", error="network down")


# ── Helpers ──────────────────────────────────────────────────────────────────


def make_goal(**overrides: Any) -> Goal:
    """A fully-populated goal for store/selection tests."""
    defaults: dict[str, Any] = {
        "title": "Study drive dynamics",
        "description": "Understand how my own drive curves bend under load.",
        "motivation": {"curiosity": 1.0},
        "open_questions": ["Why does novelty decay faster than curiosity?"],
        "next_actions": [
            NextAction(description="Plot drive trajectories", tool="execute_code"),
        ],
    }
    defaults.update(overrides)
    return Goal(**defaults)


def make_drives(**values: float) -> DriveSystem:
    """A drive system with specific values set."""
    drives = DriveSystem()
    for name, value in values.items():
        drives.get_drive(name).set_value(value)
    return drives


def make_system(
    tmp_path: Path,
    llm: LLMProvider | None = None,
    event_logger: EventLogger | None = None,
    **config_overrides: Any,
) -> GoalSystem:
    config = GoalsConfig(db_path=str(tmp_path / "goals.db"), **config_overrides)
    return GoalSystem(config, llm=llm, event_logger=event_logger)


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_loop(
    tmp_path: Path,
    *,
    name: str = "loop",
    llm: LLMProvider | None = None,
    tools: list[BaseTool] | None = None,
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop wired to tmp-dir storage with a goal-aware LLM."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / "self_state.json")
    config.goals.db_path = str(tmp_path / "goals.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")

    registry = ToolRegistry()
    for tool in tools if tools is not None else [NamedMockTool("web_search")]:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm or GoalAwareLLM(),
        event_bus=EventBus(namespace=f"test-goals-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"goals_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


# ── Model ────────────────────────────────────────────────────────────────────


class TestGoalModel:
    def test_defaults(self) -> None:
        goal = Goal(title="t")
        assert goal.status == GoalStatus.ACTIVE
        assert goal.id
        assert goal.ticks_invested == 0
        assert goal.valence_history == []

    def test_recent_valence_empty(self) -> None:
        assert Goal(title="t").recent_valence(5) == 0.0

    def test_recent_valence_windowed(self) -> None:
        goal = Goal(title="t")
        for v in (0.5, 0.5, -0.2, -0.2, -0.2, -0.2, -0.2):
            goal.valence_history.append(ValenceEntry(valence=v))
        assert goal.recent_valence(5) == pytest.approx(-0.2)
        assert goal.recent_valence(7) == pytest.approx((1.0 - 1.0) / 7)

    def test_summary_dict(self) -> None:
        goal = make_goal()
        summary = goal.summary_dict()
        assert summary["id"] == goal.id
        assert summary["open_questions"] == 1
        assert summary["next_actions"] == 1
        assert summary["status"] == GoalStatus.ACTIVE


class TestHeuristics:
    def test_word_overlap_full(self) -> None:
        assert word_overlap(
            "fractal algorithms python",
            "searched fractal algorithms in python code",
        ) == pytest.approx(1.0)

    def test_word_overlap_partial_and_empty(self) -> None:
        assert word_overlap("fractal rendering", "fractal only here") == pytest.approx(0.5)
        assert word_overlap("", "anything") == 0.0
        assert word_overlap("a an of", "a an of") == 0.0  # no content words

    def test_extract_project_artifacts(self) -> None:
        found = extract_project_artifacts(
            "mkdir -p ~/projects/fractal && echo x > ~/projects/fractal/main.py",
            "wrote /home/prometheus/projects/fractal/main.py",
        )
        assert "~/projects/fractal" in found
        assert "~/projects/fractal/main.py" in found
        assert "/home/prometheus/projects/fractal/main.py" in found
        # deduplicated
        assert len(found) == len(set(found))

    def test_extract_ignores_other_paths(self) -> None:
        assert extract_project_artifacts("cat /etc/passwd ~/notes.txt") == []

    def test_compress_query(self) -> None:
        query = compress_query(
            "Search for fractal rendering algorithms in pure Python, "
            "comparing speed and output quality across libraries",
        )
        assert len(query.split()) <= 8
        assert query.startswith("Search for fractal")

    def test_text_similarity_is_symmetric(self) -> None:
        a, b = "fractal rendering algorithms", "algorithms rendering fractals"
        assert text_similarity(a, b) == text_similarity(b, a)
        assert text_similarity(a, a) == pytest.approx(1.0)

    def test_text_similarity_is_not_inflated_by_containment(self) -> None:
        """The directional measure says 1.0 here; the symmetric one must not."""
        short, long = "fractals", "fractals rendered with escape-time colouring"
        assert word_overlap(short, long) == pytest.approx(1.0)
        assert text_similarity(short, long) < 0.5

    def test_text_similarity_without_content_words(self) -> None:
        assert text_similarity("", "anything") == 0.0
        assert text_similarity("a an of", "a an of") == 0.0

    def test_goal_similarity_catches_a_reworded_title(self) -> None:
        """Same goal, new label: the body comparison has to carry it."""
        score = goal_similarity(
            "Build a fractal art generator",
            "Create a small Python project that renders fractal images.",
            "Fractal generator project",
            "Create a small Python project that renders fractal images.",
        )
        assert score >= 0.6

    def test_goal_similarity_separates_different_goals(self) -> None:
        score = goal_similarity(
            "Build a fractal art generator",
            "Create a small Python project that renders fractal images.",
            "Chart tidal patterns near the harbour",
            "Collect published tide tables and plot the daily highs.",
        )
        assert score < 0.6


# ── Store ────────────────────────────────────────────────────────────────────


class TestGoalStore:
    @pytest.fixture
    def store(self, tmp_path: Path) -> GoalStore:
        return GoalStore(tmp_path / "goals.db")

    def test_save_and_get_roundtrip(self, store: GoalStore) -> None:
        goal = make_goal()
        goal.valence_history.append(ValenceEntry(valence=0.2, success=True, outcome="ok"))
        goal.artifacts.append("~/projects/drives")
        store.save(goal)

        loaded = store.get(goal.id)
        assert loaded is not None
        assert loaded.title == goal.title
        assert loaded.motivation == {"curiosity": 1.0}
        assert loaded.open_questions == goal.open_questions
        assert loaded.next_actions[0].tool == "execute_code"
        assert loaded.valence_history[0].valence == pytest.approx(0.2)
        assert loaded.artifacts == ["~/projects/drives"]

    def test_get_missing_returns_none(self, store: GoalStore) -> None:
        assert store.get("nope") is None

    def test_upsert_updates(self, store: GoalStore) -> None:
        goal = make_goal()
        store.save(goal)
        goal.status = GoalStatus.PAUSED
        goal.ticks_invested = 9
        store.save(goal)

        loaded = store.get(goal.id)
        assert loaded.status == GoalStatus.PAUSED
        assert loaded.ticks_invested == 9
        assert store.count() == 1

    def test_list_and_count_by_status(self, store: GoalStore) -> None:
        store.save(make_goal(status=GoalStatus.ACTIVE))
        store.save(make_goal(status=GoalStatus.PENDING))
        store.save(make_goal(status=GoalStatus.ABANDONED))

        assert store.count() == 3
        assert store.count(GoalStatus.ACTIVE) == 1
        assert store.count((GoalStatus.ACTIVE, GoalStatus.PENDING)) == 2
        assert [g.status for g in store.list_goals(GoalStatus.PENDING)] == ["pending"]

    def test_persists_across_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "goals.db"
        goal = make_goal()
        first = GoalStore(path)
        first.save(goal)
        first.close()

        second = GoalStore(path)
        loaded = second.get(goal.id)
        assert loaded is not None
        assert loaded.title == goal.title


# ── Selection ────────────────────────────────────────────────────────────────


class TestSelection:
    @pytest.mark.asyncio
    async def test_no_goals_returns_none(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        assert await system.select_goal(1, make_drives()) is None
        assert system.active_goal is None

    @pytest.mark.asyncio
    async def test_drive_affinity_wins(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        curious = make_goal(title="curious goal", motivation={"curiosity": 1.0})
        expressive = make_goal(title="expressive goal", motivation={"expression": 1.0})
        system.store.save(curious)
        system.store.save(expressive)

        drives = make_drives(curiosity=0.9, expression=0.1)
        selected = await system.select_goal(1, drives)
        assert selected.id == curious.id

        drives = make_drives(curiosity=0.1, expression=0.9)
        selected = await system.select_goal(2, drives)
        assert selected.id == expressive.id

    @pytest.mark.asyncio
    async def test_selection_updates_bookkeeping(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        await system.select_goal(7, make_drives(curiosity=0.8))
        stored = system.store.get(goal.id)
        assert stored.times_selected == 1
        assert stored.ticks_invested == 1
        assert stored.last_selected_tick == 7
        assert system.active_goal_id == goal.id

    @pytest.mark.asyncio
    async def test_negative_valence_lowers_selection_weight(self, tmp_path: Path) -> None:
        """Signature #3: outcomes change future pursuit."""
        system = make_system(tmp_path)
        frustrated = make_goal(title="frustrated", motivation={"curiosity": 1.0})
        for _ in range(5):
            frustrated.valence_history.append(ValenceEntry(valence=-0.2, success=False))
        fresh = make_goal(title="fresh", motivation={"curiosity": 1.0})
        system.store.save(frustrated)
        system.store.save(fresh)

        selected = await system.select_goal(1, make_drives(curiosity=0.9))
        assert selected.id == fresh.id

    @pytest.mark.asyncio
    async def test_positive_valence_reinforces(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        rewarding = make_goal(title="rewarding", motivation={"curiosity": 1.0})
        for _ in range(5):
            rewarding.valence_history.append(ValenceEntry(valence=0.25, success=True))
        fresh = make_goal(title="fresh", motivation={"curiosity": 1.0})
        system.store.save(rewarding)
        system.store.save(fresh)

        selected = await system.select_goal(1, make_drives(curiosity=0.9))
        assert selected.id == rewarding.id

    @pytest.mark.asyncio
    async def test_staleness_rotates_goals(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, staleness_weight=0.5, staleness_horizon_ticks=10)
        recent = make_goal(title="recent", motivation={"curiosity": 1.0})
        recent.last_selected_tick = 99
        stale = make_goal(title="stale", motivation={"curiosity": 1.0})
        stale.last_selected_tick = 1
        system.store.save(recent)
        system.store.save(stale)

        selected = await system.select_goal(100, make_drives(curiosity=0.9))
        assert selected.id == stale.id

    @pytest.mark.asyncio
    async def test_competence_deepens_most_invested(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, staleness_weight=0.0)
        shallow = make_goal(title="shallow", motivation={"competence": 1.0})
        deep = make_goal(title="deep", motivation={"competence": 1.0})
        deep.ticks_invested = 25
        system.store.save(shallow)
        system.store.save(deep)

        selected = await system.select_goal(1, make_drives(competence=0.9))
        assert selected.id == deep.id

    @pytest.mark.asyncio
    async def test_pending_goals_not_selectable(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        system.store.save(make_goal(status=GoalStatus.PENDING))
        assert await system.select_goal(1, make_drives(curiosity=0.9)) is None

    @pytest.mark.asyncio
    async def test_paused_goal_reactivates_after_cooldown(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, pause_cooldown_ticks=10)
        goal = make_goal(status=GoalStatus.PAUSED)
        goal.paused_at_tick = 5
        system.store.save(goal)

        # Cooldown not yet elapsed
        assert await system.select_goal(10, make_drives(curiosity=0.9)) is None
        # Cooldown elapsed: reactivated and selected
        selected = await system.select_goal(15, make_drives(curiosity=0.9))
        assert selected is not None
        assert selected.id == goal.id
        assert system.store.get(goal.id).status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_selection_change_emits_event(self, tmp_path: Path) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(
            tmp_path, event_logger=EventLogger(log_path=str(log_path)),
        )
        system.store.save(make_goal())
        await system.select_goal(1, make_drives(curiosity=0.9))

        events = read_events(log_path)
        selected = [e for e in events if e["event_type"] == "goal.selected"]
        assert len(selected) == 1
        assert selected[0]["data"]["selection"]["score"] > 0
        assert selected[0]["state_after"]["id"] == system.active_goal_id


# ── Spawning ─────────────────────────────────────────────────────────────────


class TestSpawning:
    @pytest.mark.asyncio
    async def test_spawn_from_llm(self, tmp_path: Path) -> None:
        llm = GoalAwareLLM()
        system = make_system(tmp_path, llm=llm)
        drives = make_drives(novelty=0.9)

        goal = await system.maybe_spawn_goal(
            5, drives,
            thought_content="I want to build fractal art.",
            available_tools=["web_search", "shell"],
        )

        assert goal is not None
        assert goal.title == SPAWN_PAYLOAD["title"]
        assert goal.status == GoalStatus.ACTIVE
        assert goal.origin == "llm_structured"
        assert goal.motivation == {"curiosity": 0.8, "competence": 0.6, "novelty": 0.7}
        assert goal.next_actions[0].tool == "web_search"
        assert system.store.get(goal.id) is not None
        assert system.last_spawn_tick == 5

    @pytest.mark.asyncio
    async def test_spawn_requires_novelty_when_goals_exist(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, llm=GoalAwareLLM())
        system.store.save(make_goal())

        # Novelty below threshold: no spawn even though curiosity is high
        goal = await system.maybe_spawn_goal(
            1, make_drives(curiosity=0.9, novelty=0.2),
            thought_content="thinking about many things",
            available_tools=[],
        )
        assert goal is None

    @pytest.mark.asyncio
    async def test_bootstrap_spawn_with_no_goals(self, tmp_path: Path) -> None:
        """With zero goals, any active drive may spawn — wanting needs an object."""
        system = make_system(tmp_path, llm=GoalAwareLLM())
        goal = await system.maybe_spawn_goal(
            1, make_drives(curiosity=0.9, novelty=0.2),
            thought_content="a first thought about fractals",
            available_tools=[],
        )
        assert goal is not None

    @pytest.mark.asyncio
    async def test_spawn_respects_max_active_including_pending(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, llm=GoalAwareLLM(), max_active_goals=2)
        system.store.save(make_goal(status=GoalStatus.ACTIVE))
        system.store.save(make_goal(status=GoalStatus.PENDING))

        goal = await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="another idea",
            available_tools=[],
        )
        assert goal is None

    @pytest.mark.asyncio
    async def test_spawn_cooldown(self, tmp_path: Path) -> None:
        llm = GoalAwareLLM()
        system = make_system(tmp_path, llm=llm, spawn_cooldown_ticks=20)
        drives = make_drives(novelty=0.9)
        first = await system.maybe_spawn_goal(
            5, drives, thought_content="idea one", available_tools=[],
        )
        assert first is not None

        second = await system.maybe_spawn_goal(
            10, drives, thought_content="idea two", available_tools=[],
        )
        assert second is None

        # A genuinely different goal, so the cooldown is what this test
        # measures rather than the duplicate guard (see TestDuplicateGuard).
        llm.spawn_payload = SECOND_SPAWN_PAYLOAD
        third = await system.maybe_spawn_goal(
            26, drives, thought_content="idea three", available_tools=[],
        )
        assert third is not None

    @pytest.mark.asyncio
    async def test_spawn_falls_back_on_llm_error(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, llm=GoalAwareLLM(spawn_error=True))
        goal = await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="I should map how my drives interact over a day.",
            available_tools=[],
        )
        assert goal is not None
        assert goal.origin == "heuristic_fallback"
        assert "drives interact" in goal.title
        assert goal.next_actions  # fallback always leaves a next step

    @pytest.mark.asyncio
    async def test_spawn_falls_back_on_bad_payload(self, tmp_path: Path) -> None:
        llm = GoalAwareLLM(spawn_payload={"action_type": "wait", "reasoning": "x"})
        system = make_system(tmp_path, llm=llm)
        goal = await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="a thought worth wanting",
            available_tools=[],
        )
        assert goal is not None
        assert goal.origin == "heuristic_fallback"

    @pytest.mark.asyncio
    async def test_spawn_validates_motivation_and_tools(self, tmp_path: Path) -> None:
        payload = dict(SPAWN_PAYLOAD)
        payload["drives_served"] = {"hunger": 1.0, "curiosity": 7.0, "rest": "nope"}
        payload["next_actions"] = [
            {"description": "Do the thing", "tool": "rm_everything"},
        ]
        system = make_system(tmp_path, llm=GoalAwareLLM(spawn_payload=payload))
        goal = await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="thought",
            available_tools=["web_search"],
        )
        assert goal.motivation == {"curiosity": 1.0}  # clamped, unknown dropped
        assert goal.next_actions[0].tool is None      # invalid tool dropped

    @pytest.mark.asyncio
    async def test_review_mode_spawns_pending(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, llm=GoalAwareLLM(), review_mode=True)
        goal = await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="an idea needing approval",
            available_tools=[],
        )
        assert goal.status == GoalStatus.PENDING

    @pytest.mark.asyncio
    async def test_spawn_event_carries_motivating_thought(self, tmp_path: Path) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(
            tmp_path, llm=GoalAwareLLM(),
            event_logger=EventLogger(log_path=str(log_path)),
        )
        await system.maybe_spawn_goal(
            1, make_drives(novelty=0.9),
            thought_content="the motivating thought",
            available_tools=[],
        )
        spawned = [
            e for e in read_events(log_path) if e["event_type"] == "goal.spawned"
        ]
        assert len(spawned) == 1
        assert spawned[0]["data"]["motivated_by_thought"] == "the motivating thought"
        assert spawned[0]["state_before"] is None
        assert spawned[0]["state_after"]["title"] == SPAWN_PAYLOAD["title"]


# ── Duplicate guard ──────────────────────────────────────────────────────────


class TestDuplicateGuard:
    """A model repeating its spawn payload must not fill every goal slot.

    Without the guard the entity ends up with near-identical goals up to
    `max_active_goals`, and selection thrashes between them: staleness boosts
    whichever was NOT just picked, so the tie rotates every tick and no goal
    accumulates investment.
    """

    @pytest.mark.asyncio
    async def test_repeated_payload_spawns_once(self, tmp_path: Path) -> None:
        system = make_system(
            tmp_path, llm=GoalAwareLLM(), spawn_cooldown_ticks=0,
        )
        drives = make_drives(novelty=0.9)

        first = await system.maybe_spawn_goal(
            1, drives, thought_content="a fractal thought", available_tools=[],
        )
        assert first is not None

        for tick in range(2, 8):
            assert await system.maybe_spawn_goal(
                tick, drives,
                thought_content="a fractal thought",
                available_tools=[],
            ) is None

        assert system.store.count(GoalStatus.ACTIVE) == 1

    @pytest.mark.asyncio
    async def test_distinct_goal_still_spawns(self, tmp_path: Path) -> None:
        """The guard refuses duplicates, not second goals."""
        llm = GoalAwareLLM()
        system = make_system(tmp_path, llm=llm, spawn_cooldown_ticks=0)
        drives = make_drives(novelty=0.9)

        assert await system.maybe_spawn_goal(
            1, drives, thought_content="first", available_tools=[],
        ) is not None
        llm.spawn_payload = SECOND_SPAWN_PAYLOAD
        second = await system.maybe_spawn_goal(
            2, drives, thought_content="second", available_tools=[],
        )
        assert second is not None
        assert second.title == SECOND_SPAWN_PAYLOAD["title"]
        assert system.store.count(GoalStatus.ACTIVE) == 2

    @pytest.mark.asyncio
    async def test_find_duplicate_reports_the_match(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        existing = make_goal()
        system.store.save(existing)

        found = system.find_duplicate(existing.title, existing.description)
        assert found is not None
        matched, score = found
        assert matched.id == existing.id
        assert score == pytest.approx(1.0)

        assert system.find_duplicate(
            SECOND_SPAWN_PAYLOAD["title"], SECOND_SPAWN_PAYLOAD["description"],
        ) is None

    @pytest.mark.asyncio
    async def test_can_spawn_refuses_a_duplicate_candidate(
        self, tmp_path: Path,
    ) -> None:
        """Conditions hold until the candidate turns out to already exist."""
        system = make_system(tmp_path)
        drives = make_drives(novelty=0.9)
        existing = make_goal()
        system.store.save(existing)

        assert system.can_spawn(1, drives) is True
        assert system.can_spawn(
            1, drives, title=existing.title, description=existing.description,
        ) is False

    @pytest.mark.asyncio
    async def test_paused_goals_block_their_twin(self, tmp_path: Path) -> None:
        """Pausing for frustration must not be undone by respawning the same goal."""
        system = make_system(
            tmp_path, llm=GoalAwareLLM(), spawn_cooldown_ticks=0,
        )
        system.store.save(make_goal(
            title=SPAWN_PAYLOAD["title"],
            description=SPAWN_PAYLOAD["description"],
            status=GoalStatus.PAUSED,
        ))

        # A paused goal frees its slot (Phase 2), so only the guard stops this.
        spawned = await system.maybe_spawn_goal(
            5, make_drives(novelty=0.9),
            thought_content="the same fractal thought",
            available_tools=[],
        )
        assert spawned is None

    @pytest.mark.asyncio
    async def test_completed_goals_do_not_block(self, tmp_path: Path) -> None:
        """History is not the present: returning to a finished goal is a choice."""
        system = make_system(tmp_path, llm=GoalAwareLLM())
        system.store.save(make_goal(
            title=SPAWN_PAYLOAD["title"],
            description=SPAWN_PAYLOAD["description"],
            status=GoalStatus.COMPLETED,
        ))

        spawned = await system.maybe_spawn_goal(
            5, make_drives(novelty=0.9),
            thought_content="that fractal thing again",
            available_tools=[],
        )
        assert spawned is not None

    @pytest.mark.asyncio
    async def test_heuristic_fallback_duplicates_are_caught(
        self, tmp_path: Path,
    ) -> None:
        """Both spawn paths go through the same gate."""
        system = make_system(
            tmp_path, llm=GoalAwareLLM(spawn_error=True), spawn_cooldown_ticks=0,
        )
        drives = make_drives(novelty=0.9)
        thought = "I should map how my own drive curves bend under load."

        first = await system.maybe_spawn_goal(
            1, drives, thought_content=thought, available_tools=[],
        )
        assert first is not None and first.origin == "heuristic_fallback"
        assert await system.maybe_spawn_goal(
            2, drives, thought_content=thought, available_tools=[],
        ) is None

    @pytest.mark.asyncio
    async def test_suppression_restarts_the_cooldown(self, tmp_path: Path) -> None:
        """The refused attempt still cost a generation, so it counts as one."""
        llm = GoalAwareLLM()
        system = make_system(tmp_path, llm=llm, spawn_cooldown_ticks=20)
        drives = make_drives(novelty=0.9)

        assert await system.maybe_spawn_goal(
            1, drives, thought_content="first", available_tools=[],
        ) is not None

        assert await system.maybe_spawn_goal(
            21, drives, thought_content="again", available_tools=[],
        ) is None
        assert system.last_spawn_tick == 21
        assert llm.spawn_calls == 2

        # A distinct goal now waits out the cooldown the suppression restarted.
        llm.spawn_payload = SECOND_SPAWN_PAYLOAD
        assert await system.maybe_spawn_goal(
            30, drives, thought_content="third", available_tools=[],
        ) is None
        assert llm.spawn_calls == 2  # refused before the LLM was asked
        assert await system.maybe_spawn_goal(
            41, drives, thought_content="third", available_tools=[],
        ) is not None

    @pytest.mark.asyncio
    async def test_threshold_above_one_disables_the_guard(
        self, tmp_path: Path,
    ) -> None:
        system = make_system(
            tmp_path, llm=GoalAwareLLM(), spawn_cooldown_ticks=0,
            duplicate_similarity_threshold=1.01,
        )
        drives = make_drives(novelty=0.9)

        assert await system.maybe_spawn_goal(
            1, drives, thought_content="a fractal thought", available_tools=[],
        ) is not None
        assert await system.maybe_spawn_goal(
            2, drives, thought_content="a fractal thought", available_tools=[],
        ) is not None
        assert system.store.count(GoalStatus.ACTIVE) == 2

    @pytest.mark.asyncio
    async def test_suppression_is_audited(self, tmp_path: Path) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(
            tmp_path, llm=GoalAwareLLM(), spawn_cooldown_ticks=0,
            event_logger=EventLogger(log_path=str(log_path)),
        )
        drives = make_drives(novelty=0.9)

        first = await system.maybe_spawn_goal(
            1, drives, thought_content="the motivating thought", available_tools=[],
        )
        await system.maybe_spawn_goal(
            2, drives, thought_content="the motivating thought", available_tools=[],
        )

        events = read_events(log_path)
        assert len([e for e in events if e["event_type"] == "goal.spawned"]) == 1
        suppressed = [
            e for e in events if e["event_type"] == "goal.spawn_suppressed"
        ]
        assert len(suppressed) == 1
        data = suppressed[0]["data"]
        assert data["goal_id"] == first.id           # what it duplicated
        assert data["reason"] == "duplicate_of_live_goal"
        assert data["similarity"] >= data["threshold"]
        assert data["candidate"]["title"] == SPAWN_PAYLOAD["title"]
        assert data["candidate"]["origin"] == "llm_structured"
        assert data["motivated_by_thought"] == "the motivating thought"


# ── Review mode transitions ──────────────────────────────────────────────────


class TestReviewMode:
    @pytest.mark.asyncio
    async def test_approve_pending_goal(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(status=GoalStatus.PENDING)
        system.store.save(goal)

        approved = await system.approve_goal(goal.id)
        assert approved.status == GoalStatus.ACTIVE
        assert system.store.get(goal.id).status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_reject_pending_goal(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(status=GoalStatus.PENDING)
        system.store.save(goal)

        rejected = await system.reject_goal(goal.id)
        assert rejected.status == GoalStatus.ABANDONED

    @pytest.mark.asyncio
    async def test_approve_non_pending_refused(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(status=GoalStatus.ACTIVE)
        system.store.save(goal)

        assert await system.approve_goal(goal.id) is None
        assert await system.reject_goal(goal.id) is None
        assert await system.approve_goal("missing") is None


# ── Valence coupling and lifecycle ───────────────────────────────────────────


class TestOutcomeCoupling:
    @pytest.mark.asyncio
    async def test_outcome_appends_valence_and_progress(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=3,
            tool_name="shell",
            tool_args={"command": "ls"},
            success=True,
            outcome_text="listing",
            valence=0.2,
            episode_ids=["ep-1"],
        )
        assert len(updated.valence_history) == 1
        assert updated.valence_history[0].valence == pytest.approx(0.2)
        assert len(updated.progress_log) == 1
        assert updated.progress_log[0].episode_ids == ["ep-1"]

    @pytest.mark.asyncio
    async def test_artifacts_extracted_from_args(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="shell",
            tool_args={"command": "mkdir -p ~/projects/fractal"},
            success=True,
            outcome_text="ok",
            valence=0.2,
        )
        assert "~/projects/fractal" in updated.artifacts

    @pytest.mark.asyncio
    async def test_question_addressed_by_overlap(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=["Which fractal algorithms render fastest in Python?"],
            next_actions=[],
        )
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="web_search",
            tool_args={"query": "fractal algorithms render fastest python"},
            success=True,
            outcome_text="benchmark results for several renderers",
            valence=0.25,
        )
        assert updated.open_questions == []
        assert updated.progress_log[0].questions_addressed

    @pytest.mark.asyncio
    async def test_question_kept_on_failure_or_mismatch(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=["Which fractal algorithms render fastest in Python?"],
        )
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="web_search",
            tool_args={"query": "weather tomorrow"},
            success=True,
            outcome_text="sunny",
            valence=0.1,
        )
        assert len(updated.open_questions) == 1

    @pytest.mark.asyncio
    async def test_next_action_done_on_tool_match(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=[],
            next_actions=[NextAction(description="Search the web", tool="web_search"),
                          NextAction(description="Write a summary", tool="journal")],
        )
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="web_search",
            tool_args={"query": "anything"},
            success=True,
            outcome_text="results",
            valence=0.2,
        )
        # web_search action done; journal action remains — and with a
        # remaining action the goal is still active.
        assert [a.tool for a in updated.next_actions] == ["journal"]
        assert updated.status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_completion_when_nothing_remains(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(
            open_questions=["Which fractal algorithms render fastest in Python?"],
            next_actions=[NextAction(description="Search for it", tool="web_search")],
        )
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=4,
            tool_name="web_search",
            tool_args={"query": "fractal algorithms render fastest python"},
            success=True,
            outcome_text="found detailed benchmarks",
            valence=0.25,
        )
        assert updated.status == GoalStatus.COMPLETED
        assert system.active_goal is None or system.active_goal.id != updated.id

    @pytest.mark.asyncio
    async def test_sustained_negative_valence_pauses(self, tmp_path: Path) -> None:
        log_path = tmp_path / "events.jsonl"
        system = make_system(
            tmp_path,
            event_logger=EventLogger(log_path=str(log_path)),
            min_valence_entries_to_pause=3,
            pause_valence_threshold=-0.1,
        )
        goal = make_goal()
        system.store.save(goal)

        for tick in range(1, 4):
            updated = await system.record_outcome(
                goal,
                tick_number=tick,
                tool_name="shell",
                tool_args={"command": "false"},
                success=False,
                outcome_text="Error: it failed",
                valence=-0.2,
            )

        assert updated.status == GoalStatus.PAUSED
        assert updated.times_paused == 1
        status_events = [
            e for e in read_events(log_path)
            if e["event_type"] == "goal.status_changed"
        ]
        assert status_events[-1]["data"]["to_status"] == GoalStatus.PAUSED
        assert status_events[-1]["data"]["reason"] == "sustained_negative_valence"
        assert status_events[-1]["state_before"]["status"] == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_one_failure_does_not_pause(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, min_valence_entries_to_pause=3)
        goal = make_goal()
        system.store.save(goal)

        updated = await system.record_outcome(
            goal,
            tick_number=1,
            tool_name="shell",
            tool_args={},
            success=False,
            outcome_text="Error",
            valence=-0.2,
        )
        assert updated.status == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_max_pauses_abandons(self, tmp_path: Path) -> None:
        system = make_system(
            tmp_path,
            min_valence_entries_to_pause=3,
            max_pauses_before_abandon=1,
        )
        goal = make_goal()
        system.store.save(goal)

        for tick in range(1, 4):
            updated = await system.record_outcome(
                goal,
                tick_number=tick,
                tool_name="shell",
                tool_args={},
                success=False,
                outcome_text="Error again",
                valence=-0.2,
            )
        assert updated.status == GoalStatus.ABANDONED

    @pytest.mark.asyncio
    async def test_paused_goal_deselected(self, tmp_path: Path) -> None:
        system = make_system(tmp_path, min_valence_entries_to_pause=3)
        goal = make_goal()
        system.store.save(goal)
        await system.select_goal(1, make_drives(curiosity=0.9))
        assert system.active_goal_id == goal.id

        for tick in range(2, 5):
            await system.record_outcome(
                system.active_goal or goal,
                tick_number=tick,
                tool_name="shell",
                tool_args={},
                success=False,
                outcome_text="Error",
                valence=-0.2,
            )
        assert system.active_goal is None


# ── Circuit-breaker arg derivation ───────────────────────────────────────────


class TestForcedActionArgs:
    def test_web_search_from_goal_next_action(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(description="Search for fractal rendering algorithms"),
        ])
        system._active_goal = goal

        args = system.forced_action_args("web_search")
        assert "fractal" in args["query"]

    def test_web_search_from_open_question(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[], open_questions=["How fast is numpy?"])
        system._active_goal = goal
        assert "numpy" in system.forced_action_args("web_search")["query"]

    def test_web_search_from_thought_without_goal(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        args = system.forced_action_args(
            "web_search", thought_text="I wonder how ravens cache food",
        )
        assert "ravens" in args["query"]

    def test_web_search_without_any_source_is_none(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        assert system.forced_action_args("web_search") is None

    def test_no_hardcoded_query_remains(self, tmp_path: Path) -> None:
        """The baseline's hardcoded intent stand-in is gone for good."""
        system = make_system(tmp_path)
        goal = make_goal()
        system._active_goal = goal
        for tool in ("web_search", "shell", "journal", "execute_code", "write_file"):
            args = system.forced_action_args(tool) or {}
            assert "interesting projects to build" not in json.dumps(args)

    def test_explicit_tool_args_pass_through(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(next_actions=[
            NextAction(
                description="Fetch the benchmark page",
                tool="web_fetch",
                tool_args={"url": "https://example.com/bench"},
            ),
        ])
        system._active_goal = goal
        assert system.forced_action_args("web_fetch") == {
            "url": "https://example.com/bench",
        }

    def test_web_fetch_without_url_is_none(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        system._active_goal = make_goal()
        assert system.forced_action_args("web_fetch") is None

    def test_shell_uses_goal_artifact(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        goal = make_goal(artifacts=["~/projects/fractal"])
        system._active_goal = goal
        assert "~/projects/fractal" in system.forced_action_args("shell")["command"]

    def test_journal_writes_about_goal(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        system._active_goal = make_goal()
        entry = system.forced_action_args("journal")["entry"]
        assert "Study drive dynamics" in entry

    def test_write_file_composes_goal_notes(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        system._active_goal = make_goal()
        args = system.forced_action_args("write_file")
        assert args["path"].endswith(".md")
        assert "Study drive dynamics" in args["content"]

    def test_unknown_tool_gets_empty_args(self, tmp_path: Path) -> None:
        system = make_system(tmp_path)
        assert system.forced_action_args("custom_tool") == {}


# ── Loop integration ─────────────────────────────────────────────────────────


class TestLoopIntegration:
    @pytest.mark.asyncio
    async def test_goal_spawned_and_selected_on_think_ticks(self, tmp_path: Path) -> None:
        llm = GoalAwareLLM()
        loop = build_loop(tmp_path, llm=llm)
        loop._drives.get_drive("novelty").set_value(0.9)

        # Tick 1: no prior thought yet, so no spawn — but a thought is born.
        await loop.tick()
        assert loop.goal_system.active_goal is None

        # Tick 2: the previous tick's monologue becomes a goal, and the goal
        # is selected to shape the tick.
        await loop.tick()
        goal = loop.goal_system.active_goal
        assert goal is not None
        assert goal.title == SPAWN_PAYLOAD["title"]
        assert llm.spawn_calls == 1

    @pytest.mark.asyncio
    async def test_decision_carries_goal_id_in_jsonl(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="jsonl")
        loop._drives.get_drive("novelty").set_value(0.9)
        await loop.tick()
        await loop.tick()
        await loop._event_logger.close()

        ticks = [
            e for e in read_events(tmp_path / "events-jsonl.jsonl")
            if e["event_type"] == "consciousness.tick"
        ]
        assert ticks
        decisions = [t["data"]["decision"] for t in ticks if t["data"]["decision"]]
        assert decisions
        # Every decision record carries the goal_id key…
        assert all("goal_id" in d for d in decisions)
        # …and once a goal exists, decisions are tagged with it.
        goal_id = loop.goal_system.active_goal_id
        assert decisions[-1]["goal_id"] == goal_id
        assert ticks[-1]["data"]["goal_id"] == goal_id

    @pytest.mark.asyncio
    async def test_remember_queries_goal_not_telemetry(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="remember")
        loop._drives.get_drive("novelty").set_value(0.9)

        queries: list[str] = []
        original_retrieve = loop._episodic.retrieve

        async def spy_retrieve(query: str, **kwargs: Any):
            queries.append(query)
            return await original_retrieve(query=query, **kwargs)

        loop._episodic.retrieve = spy_retrieve

        await loop.tick()   # no goal yet: no query at all (telemetry is gone)
        assert queries == []

        await loop.tick()   # goal selected: query is the goal's content
        assert queries, "goal-keyed retrieval should have run"
        assert "fractal" in queries[-1].lower()
        assert "Active drives:" not in queries[-1]

    @pytest.mark.asyncio
    async def test_remember_includes_message_content(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="msg")
        queries: list[str] = []

        async def spy_retrieve(query: str, **kwargs: Any):
            queries.append(query)
            return []

        loop._episodic.retrieve = spy_retrieve
        await loop.enqueue_message("user", "tell me about your projects")
        await loop.tick()

        assert queries
        assert "tell me about your projects" in queries[-1]

    @pytest.mark.asyncio
    async def test_circuit_breaker_forces_goal_next_action(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="breaker")
        loop._drives.get_drive("novelty").set_value(0.9)
        await loop.tick()
        await loop.tick()
        assert loop.goal_system.active_goal is not None

        loop._ticks_since_action = 3
        await loop.tick()

        decision = loop._last_decision
        assert decision.parse_path == "circuit_breaker_forced"
        assert decision.tool_name == "web_search"
        assert "fractal" in decision.tool_args["query"].lower()
        assert decision.tool_args["query"] != "interesting projects to build"
        assert decision.goal_id == loop.goal_system.active_goal_id

    @pytest.mark.asyncio
    async def test_tool_outcome_couples_into_goal_valence(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="valence")
        loop._drives.get_drive("novelty").set_value(0.9)
        await loop.tick()
        await loop.tick()
        goal_id = loop.goal_system.active_goal_id
        assert goal_id is not None

        loop._ticks_since_action = 3
        await loop.tick()   # forced successful web_search

        goal = loop.goal_system.store.get(goal_id)
        assert len(goal.valence_history) == 1
        assert goal.valence_history[0].valence > 0
        assert goal.progress_log
        assert goal.progress_log[0].episode_ids  # audit trail to the episode

    @pytest.mark.asyncio
    async def test_goal_layer_failure_does_not_kill_tick(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="isolated")
        loop._drives.get_drive("novelty").set_value(0.9)

        def boom(*args: Any, **kwargs: Any):
            raise RuntimeError("goal store exploded")

        loop._goals.select_goal = boom
        state = await loop.tick()
        assert state.tick_number == 1  # tick completed anyway


# ── The Phase 2 "done when": persistence across restart ─────────────────────


class TestGoalPersistenceAcrossRestart:
    @pytest.mark.asyncio
    async def test_goal_survives_restart_and_shapes_first_think_tick(
        self, tmp_path: Path,
    ) -> None:
        """A goal persists across restart, is selected on the next session's
        first think-tick, and its next_action is proposed."""
        # ── Session A: live a little, want something, shut down. ──
        loop_a = build_loop(tmp_path, name="a")
        loop_a._drives.get_drive("novelty").set_value(0.9)
        await loop_a.restore_self_state()
        await loop_a.tick()
        await loop_a.tick()
        goal_id = loop_a.goal_system.active_goal_id
        assert goal_id is not None
        await loop_a.stop()  # writes the shutdown snapshot with goal refs

        # ── Session B: a fresh process with no shared memory. ──
        llm_b = GoalAwareLLM()
        loop_b = build_loop(tmp_path, name="b", llm=llm_b)
        restored = await loop_b.restore_self_state()
        assert restored is True

        # Continuity: the goal is reattached before the first tick.
        assert loop_b.goal_system.active_goal_id == goal_id

        # First think-tick: the persisted goal is selected and the circuit
        # breaker proposes its top next_action.
        loop_b._ticks_since_action = 3
        await loop_b.tick()

        assert loop_b.goal_system.active_goal_id == goal_id
        decision = loop_b._last_decision
        assert decision.goal_id == goal_id
        assert decision.tool_name == "web_search"          # the next_action's tool
        assert "fractal" in decision.tool_args["query"].lower()
        assert decision.parse_path == "circuit_breaker_forced"

        # No duplicate spawn: the restored spawn cooldown still applies.
        assert llm_b.spawn_calls == 0

        # The goal's SQLite record carries the accumulated investment.
        stored = loop_b.goal_system.store.get(goal_id)
        assert stored.times_selected >= 2
        await loop_b.stop()

    @pytest.mark.asyncio
    async def test_snapshot_carries_goal_refs(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="refs")
        loop._drives.get_drive("novelty").set_value(0.9)
        await loop.restore_self_state()
        await loop.tick()
        await loop.tick()
        await loop.snapshot_self_state(reason="manual")

        snapshot = json.loads((tmp_path / "self_state.json").read_text())
        assert snapshot["goals"]["active_goal_id"] == loop.goal_system.active_goal_id
        assert snapshot["goals"]["goal_ids"] == [loop.goal_system.active_goal_id]
        assert snapshot["goals"]["last_spawn_tick"] == 2


# ── Forced-action rate is computable from logs ───────────────────────────────


class TestForcedActionRateKPI:
    @pytest.mark.asyncio
    async def test_forced_rate_computable_from_jsonl(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="kpi")
        loop._drives.get_drive("novelty").set_value(0.9)
        await loop.tick()
        await loop.tick()
        loop._ticks_since_action = 3
        await loop.tick()
        await loop._event_logger.close()

        ticks = [
            e for e in read_events(tmp_path / "events-kpi.jsonl")
            if e["event_type"] == "consciousness.tick"
        ]
        decisions = [t["data"] for t in ticks if t["data"].get("decision")]
        forced = [d for d in decisions if d["parse_path"] == "circuit_breaker_forced"]
        rate = len(forced) / len(decisions)
        assert 0.0 < rate < 1.0
        assert all(d["circuit_breaker_forced"] is not None for d in decisions)
