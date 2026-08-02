"""Tests for Phase 5's safety rails — the in-repo half of containment.

Covers the phase's "done when" criteria:
- the action rate limiter (rolling window, forced REST on breach, no path
  around it — not even the circuit breaker) and the kill file (`data/STOP`
  snapshots state and halts cleanly, and keeps the entity halted across a
  restart) both have coverage;
- `web_fetch`, `api_call` and `web_search` emit a `net_request` event with the
  full URL BEFORE the request leaves, and the app wires the audit sink into
  every network tool;
- goal review mode works end to end through its API endpoints.
"""

import ast
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from prometheus.api.routes import router
from prometheus.api.server import PrometheusApp
from prometheus.config import PrometheusConfig, SafetyConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.decision import ActionType
from prometheus.core.drives import DriveSystem
from prometheus.core.goals import Goal, GoalStatus
from prometheus.core.safety import (
    MEANINGFUL_TOOLS,
    ActionRateLimiter,
    KillFile,
)
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.api_caller import APICallerTool
from prometheus.tools.audit import audit_net_request
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.web_fetch import WebFetchTool
from prometheus.tools.web_search import BRAVE_SEARCH_URL, WebSearchTool


# ── Mocks and helpers ────────────────────────────────────────────────────────


SPAWN_PAYLOAD: dict[str, Any] = {
    "title": "Map my own drive dynamics",
    "description": "Plot how novelty and curiosity interact over a long run.",
    "open_questions": ["Does novelty decay faster than curiosity?"],
    "next_actions": [
        {"description": "Search for drive dynamics literature", "tool": "web_search"},
    ],
    "drives_served": {"curiosity": 0.8, "novelty": 0.7},
}


class ActingLLM(LLMProvider):
    """Mock LLM that always decides to use a tool, and spawns goals on demand.

    The rate limiter's whole job is to refuse actions, so the tests need a mind
    that keeps asking for them.
    """

    def __init__(
        self,
        tool_name: str = "web_search",
        tool_args: dict[str, Any] | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.tool_args = tool_args if tool_args is not None else {"query": "fractals"}
        self.decision_calls = 0

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="I want to look something up about fractal rendering.",
            model="mock-model",
            usage={"input_tokens": 5, "output_tokens": 10},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        if "title" in schema.get("properties", {}):
            return dict(SPAWN_PAYLOAD)
        self.decision_calls += 1
        return {
            "action_type": "tool_use",
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args),
            "reasoning": "Curiosity says look it up",
        }

    async def close(self) -> None:
        pass


class NamedMockTool(BaseTool):
    """Mock tool with a configurable name."""

    def __init__(self, tool_name: str = "web_search") -> None:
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
        return ["curiosity", "novelty"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="Found 3 results", metadata={"count": 3})


class RecordingSink:
    """Captures `net_request` calls the way `EventLogger` would receive them."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def log_net_request(
        self,
        tool: str,
        url: str,
        method: str = "GET",
        data: dict[str, Any] | None = None,
    ) -> None:
        self.requests.append(
            {"tool": tool, "url": url, "method": method, "data": data or {}},
        )


class ExplodingSink:
    """A sink that fails — the audit must never break the tool."""

    async def log_net_request(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("log volume exceeded")


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def events_of(path: Path, event_type: str) -> list[dict[str, Any]]:
    return [e for e in read_events(path) if e["event_type"] == event_type]


def make_drives(**values: float) -> DriveSystem:
    drives = DriveSystem()
    for name, value in values.items():
        drives.get_drive(name).set_value(value)
    return drives


def build_loop(
    tmp_path: Path,
    *,
    name: str = "safety",
    llm: LLMProvider | None = None,
    tools: list[BaseTool] | None = None,
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop on tmp-dir storage, with safety rails configurable."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / "self_state.json")
    config.goals.db_path = str(tmp_path / "goals.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.background.enabled = False

    registry = ToolRegistry()
    for tool in tools if tools is not None else [NamedMockTool("web_search")]:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm or ActingLLM(),
        event_bus=EventBus(namespace=f"test-safety-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"safety_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


# ── Action rate limiter (unit) ───────────────────────────────────────────────


class TestActionRateLimiter:
    """The rolling-window cap on meaningful tool actions."""

    def test_fresh_limiter_allows(self) -> None:
        limiter = ActionRateLimiter(max_actions=3, window_seconds=60.0)
        assert not limiter.would_breach()
        assert limiter.count() == 0

    def test_records_count_toward_the_window(self) -> None:
        limiter = ActionRateLimiter(max_actions=3, window_seconds=60.0)
        limiter.record("shell")
        limiter.record("web_fetch")
        assert limiter.count() == 2
        assert limiter.total_recorded == 2
        assert not limiter.would_breach()

    def test_breaches_at_the_cap(self) -> None:
        limiter = ActionRateLimiter(max_actions=2, window_seconds=60.0)
        limiter.record("shell")
        limiter.record("shell")
        assert limiter.would_breach()

    def test_window_rolls(self) -> None:
        """Actions older than the window stop counting."""
        now = time.time()
        limiter = ActionRateLimiter(max_actions=2, window_seconds=3600.0)
        limiter.record("shell", now=now - 4000)
        limiter.record("shell", now=now - 3700)
        assert limiter.count(now) == 0
        assert not limiter.would_breach(now)

    def test_rolling_not_bucketed(self) -> None:
        """60/hour must not permit 120 across a clock-hour boundary."""
        now = time.time()
        limiter = ActionRateLimiter(max_actions=60, window_seconds=3600.0)
        for i in range(60):
            limiter.record("shell", now=now - 1800 + i)  # all in the last half hour
        assert limiter.would_breach(now)
        # …and still breaching 59 minutes later, because they are still inside
        # the rolling window.
        assert limiter.would_breach(now + 1700)

    def test_disabled_never_breaches_but_still_counts(self) -> None:
        limiter = ActionRateLimiter(max_actions=1, window_seconds=60.0, enabled=False)
        limiter.record("shell")
        limiter.record("shell")
        assert not limiter.would_breach()
        assert limiter.count() == 2  # the log stays truthful about what happened

    def test_zero_cap_refuses_everything(self) -> None:
        limiter = ActionRateLimiter(max_actions=0, window_seconds=60.0)
        assert limiter.would_breach()
        assert limiter.seconds_until_slot() == pytest.approx(60.0)

    def test_seconds_until_slot(self) -> None:
        now = time.time()
        limiter = ActionRateLimiter(max_actions=2, window_seconds=100.0)
        limiter.record("shell", now=now - 60)
        limiter.record("shell", now=now - 10)
        assert limiter.seconds_until_slot(now) == pytest.approx(40.0, abs=0.5)

    def test_no_wait_when_budget_remains(self) -> None:
        limiter = ActionRateLimiter(max_actions=5, window_seconds=100.0)
        limiter.record("shell")
        assert limiter.seconds_until_slot() == 0.0

    def test_note_breach_counts(self) -> None:
        limiter = ActionRateLimiter(max_actions=0)
        assert limiter.note_breach() == 1
        assert limiter.note_breach() == 2
        assert limiter.breaches == 2

    def test_export_load_roundtrip(self) -> None:
        limiter = ActionRateLimiter(max_actions=5, window_seconds=3600.0)
        limiter.record("shell")
        limiter.record("web_fetch")
        exported = limiter.export()

        restored = ActionRateLimiter(max_actions=5, window_seconds=3600.0)
        assert restored.load(exported) == 2
        assert restored.count() == 2

    def test_load_drops_stale_entries(self) -> None:
        now = time.time()
        limiter = ActionRateLimiter(max_actions=5, window_seconds=100.0)
        assert limiter.load([(now - 500, "shell"), (now - 10, "web_fetch")]) == 1
        assert limiter.count() == 1

    def test_load_ignores_malformed_entries(self) -> None:
        limiter = ActionRateLimiter(max_actions=5, window_seconds=100.0)
        assert limiter.load([("not-a-time", "shell"), (time.time(), "ok")]) == 1

    def test_snapshot_shape(self) -> None:
        limiter = ActionRateLimiter(max_actions=4, window_seconds=60.0)
        limiter.record("shell")
        snap = limiter.snapshot()
        assert snap["enabled"] is True
        assert snap["actions_in_window"] == 1
        assert snap["max_actions"] == 4
        assert snap["remaining"] == 3
        assert snap["tools"] == sorted(MEANINGFUL_TOOLS)

    def test_meaningful_tools_matches_the_breaker_set(self) -> None:
        """One definition of 'real action', shared with the circuit breaker."""
        assert MEANINGFUL_TOOLS == {
            "shell", "web_search", "web_fetch", "write_file",
            "execute_code", "read_file",
        }


# ── Kill file (unit) ─────────────────────────────────────────────────────────


class TestKillFile:
    """`touch data/STOP` — the manual brake."""

    def test_absent(self, tmp_path: Path) -> None:
        kill = KillFile(tmp_path / "STOP")
        assert not kill.exists()
        assert kill.read() is None

    def test_present(self, tmp_path: Path) -> None:
        path = tmp_path / "STOP"
        path.write_text("watchdog: heartbeat stale\n")
        kill = KillFile(path)
        stamp = kill.read()
        assert stamp is not None
        assert stamp["note"] == "watchdog: heartbeat stale"
        assert stamp["readable"] is True
        assert stamp["age_seconds"] >= 0.0

    def test_empty_file_still_halts(self, tmp_path: Path) -> None:
        path = tmp_path / "STOP"
        path.touch()
        assert KillFile(path).read() is not None

    def test_disabled_ignores_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "STOP"
        path.touch()
        kill = KillFile(path, enabled=False)
        assert not kill.exists()
        assert kill.read() is None

    def test_unreadable_file_still_halts(self, tmp_path: Path) -> None:
        """Fail closed: an unreadable brake is still a pulled brake."""
        path = tmp_path / "STOP"
        path.mkdir()  # a directory: exists, but read_text raises
        stamp = KillFile(path).read()
        assert stamp is not None
        assert stamp["readable"] is False
        assert "unreadable" in stamp["note"]

    def test_note_is_truncated(self, tmp_path: Path) -> None:
        path = tmp_path / "STOP"
        path.write_text("x" * 5000)
        stamp = KillFile(path).read()
        assert stamp is not None
        assert len(stamp["note"]) == 500

    def test_summary(self, tmp_path: Path) -> None:
        path = tmp_path / "STOP"
        kill = KillFile(path)
        assert kill.summary()["present"] is False
        path.write_text("stopping for maintenance")
        summary = kill.summary()
        assert summary["present"] is True
        assert summary["note"] == "stopping for maintenance"
        assert summary["path"] == str(path)


# ── Rate limiter in the loop ─────────────────────────────────────────────────


class TestRateLimiterInLoop:
    """The limiter bounds doing, never thinking, and nothing routes around it."""

    @pytest.mark.asyncio
    async def test_meaningful_action_charges_the_window(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="charge")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_decision is not None
        assert loop._last_decision.action_type == ActionType.TOOL_USE
        assert loop.rate_limiter.count() == 1

    @pytest.mark.asyncio
    async def test_breach_forces_rest(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=1)
        loop = build_loop(tmp_path, name="breach", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)

        await loop.tick()  # spends the single action
        tool = loop._tools.get("web_search")
        assert len(tool.calls) == 1

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()  # budget spent -> forced REST

        assert loop._last_decision.action_type == ActionType.REST
        assert loop._last_decision.parse_path == "rate_limited_rest"
        assert len(tool.calls) == 1  # the tool never ran again
        assert loop.rate_limiter.breaches == 1

    @pytest.mark.asyncio
    async def test_breach_emits_a_loud_event(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        loop = build_loop(tmp_path, name="event", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        limited = events_of(tmp_path / "events-event.jsonl", "safety.rate_limited")
        assert len(limited) == 1
        data = limited[0]["data"]
        assert data["suppressed_tool"] == "web_search"
        assert data["reason"] == "max_actions_per_window"
        assert data["rate_limit"]["max_actions"] == 0
        assert data["suppressed_parse_path"] == "structured"

    @pytest.mark.asyncio
    async def test_circuit_breaker_cannot_route_around_the_brake(
        self, tmp_path: Path,
    ) -> None:
        """The forced action is a decision like any other — it is rate limited."""
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        loop = build_loop(tmp_path, name="forced", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        loop._ticks_since_action = 5  # breaker is primed
        await loop.tick()

        assert loop._last_decision.parse_path == "rate_limited_rest"
        assert loop._tools.get("web_search").calls == []
        limited = events_of(tmp_path / "events-forced.jsonl", "safety.rate_limited")
        assert limited[0]["data"]["suppressed_parse_path"] == "circuit_breaker_forced"

    @pytest.mark.asyncio
    async def test_non_meaningful_tools_are_not_limited(self, tmp_path: Path) -> None:
        """Journalling is the entity talking to itself, not touching the world."""
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        loop = build_loop(
            tmp_path, name="journal", config=config,
            llm=ActingLLM(tool_name="journal", tool_args={"entry": "a note"}),
            tools=[NamedMockTool("journal")],
        )
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_decision.action_type == ActionType.TOOL_USE
        assert loop._tools.get("journal").calls  # it ran
        assert loop.rate_limiter.count() == 0

    @pytest.mark.asyncio
    async def test_thinking_is_never_limited(self, tmp_path: Path) -> None:
        """A braked entity keeps its inner life: thought, memory, goals."""
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        loop = build_loop(tmp_path, name="think", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._current_thought is not None
        assert loop._current_thought.content

    @pytest.mark.asyncio
    async def test_disabled_limiter_lets_actions_through(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0, rate_limit_enabled=False)
        loop = build_loop(tmp_path, name="off", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._last_decision.action_type == ActionType.TOOL_USE
        assert loop._tools.get("web_search").calls
        assert loop.rate_limiter.count() == 1  # still counted, just not enforced

    @pytest.mark.asyncio
    async def test_brake_does_not_poison_goal_valence(self, tmp_path: Path) -> None:
        """The operator's brake is not the goal's failure.

        Valence coupling keys on TOOL_USE outcomes, so a substituted REST must
        leave the goal's valence history alone — otherwise a rate-limited night
        would pause or abandon perfectly good goals.
        """
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=0)
        loop = build_loop(tmp_path, name="valence", config=config)
        goal = Goal(title="Study fractals", motivation={"curiosity": 1.0})
        loop.goal_system.store.save(goal)
        loop._drives.get_drive("curiosity").set_value(0.95)

        await loop.tick()

        assert loop._last_decision.parse_path == "rate_limited_rest"
        assert loop.goal_system.store.get(goal.id).valence_history == []

    @pytest.mark.asyncio
    async def test_window_survives_a_restart(self, tmp_path: Path) -> None:
        """A safety budget that resets on restart is not a budget."""
        config = PrometheusConfig()
        config.safety = SafetyConfig(max_actions_per_hour=1)
        loop = build_loop(tmp_path, name="persist", config=config)
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        assert loop.rate_limiter.count() == 1
        await loop.snapshot_self_state(reason="manual")

        config2 = PrometheusConfig()
        config2.safety = SafetyConfig(max_actions_per_hour=1)
        revived = build_loop(tmp_path, name="persist", config=config2)
        await revived.restore_self_state()

        assert revived.rate_limiter.count() == 1
        assert revived.rate_limiter.would_breach()  # still braked after reboot

    @pytest.mark.asyncio
    async def test_old_snapshots_restore_with_a_full_budget(
        self, tmp_path: Path,
    ) -> None:
        """Phase-1..4 snapshots have no window field; that must not break."""
        loop = build_loop(tmp_path, name="oldsnap")
        await loop.snapshot_self_state(reason="manual")
        path = tmp_path / "self_state.json"
        document = json.loads(path.read_text())
        document["loop"].pop("action_rate_window", None)
        path.write_text(json.dumps(document))

        revived = build_loop(tmp_path, name="oldsnap")
        assert await revived.restore_self_state()
        assert revived.rate_limiter.count() == 0

    @pytest.mark.asyncio
    async def test_safety_summary(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="summary")
        summary = loop.safety_summary()
        assert summary["halted_by_kill_file"] is False
        assert summary["rate_limit"]["max_actions"] == 60
        assert summary["kill_file"]["path"].endswith("STOP")


# ── Kill file in the loop ────────────────────────────────────────────────────


class TestKillFileInLoop:
    """`data/STOP` snapshots the self and halts cognition cleanly."""

    def _configure(self, tmp_path: Path) -> tuple[PrometheusConfig, Path]:
        stop = tmp_path / "STOP"
        config = PrometheusConfig()
        config.safety = SafetyConfig(kill_file_path=str(stop))
        return config, stop

    @pytest.mark.asyncio
    async def test_tick_halts_and_snapshots(self, tmp_path: Path) -> None:
        config, stop = self._configure(tmp_path)
        loop = build_loop(tmp_path, name="halt", config=config)
        loop._is_running = True
        await loop.tick()  # a normal tick first, so there is a self to save
        ticks_before = loop._tick_number

        stop.write_text("watchdog: anomaly rate exceeded")
        state = await loop.tick()

        assert loop.halted_by_kill_file
        assert not loop.is_running
        assert loop._tick_number == ticks_before  # the halted tick never ran
        assert state.halted_by_kill_file is True
        assert Path(config.persistence.path).exists()

        events = read_events(tmp_path / "events-halt.jsonl")
        halts = [e for e in events if e["event_type"] == "safety.kill_file"]
        assert len(halts) == 1
        assert halts[0]["data"]["note"] == "watchdog: anomaly rate exceeded"
        assert halts[0]["data"]["reason"] == "tick"
        assert halts[0]["data"]["snapshot_written"] is True
        snapshots = [
            e for e in events
            if e["event_type"] == "self_state.snapshot"
            and e["data"]["reason"] == "kill_file"
        ]
        assert len(snapshots) == 1

    @pytest.mark.asyncio
    async def test_halt_is_logged_once(self, tmp_path: Path) -> None:
        config, stop = self._configure(tmp_path)
        loop = build_loop(tmp_path, name="once", config=config)
        stop.touch()
        await loop.tick()
        await loop.tick()
        await loop.tick()

        halts = events_of(tmp_path / "events-once.jsonl", "safety.kill_file")
        assert len(halts) == 1
        assert loop.halted_by_kill_file

    @pytest.mark.asyncio
    async def test_start_refuses_while_the_brake_is_on(self, tmp_path: Path) -> None:
        """A restart must not undo a watchdog's stop."""
        config, stop = self._configure(tmp_path)
        stop.write_text("stopped by operator")
        loop = build_loop(tmp_path, name="boot", config=config)

        await loop.start()

        assert not loop.is_running
        assert loop.halted_by_kill_file
        assert loop._task is None
        # Boot halts do NOT snapshot: nothing has been lived or even restored,
        # so writing would put a default self over a good one.
        assert not Path(config.persistence.path).exists()
        halts = events_of(tmp_path / "events-boot.jsonl", "safety.kill_file")
        assert halts[0]["data"]["reason"] == "boot"
        assert halts[0]["data"]["snapshot_written"] is False

    @pytest.mark.asyncio
    async def test_start_resumes_once_the_file_is_gone(self, tmp_path: Path) -> None:
        config, stop = self._configure(tmp_path)
        stop.touch()
        loop = build_loop(tmp_path, name="resume", config=config)
        await loop.start()
        assert not loop.is_running

        stop.unlink()
        revived = build_loop(tmp_path, name="resume", config=config)
        await revived.start()
        try:
            assert revived.is_running
        finally:
            await revived.stop()

    @pytest.mark.asyncio
    async def test_same_loop_can_be_restarted_once_the_brake_is_off(
        self, tmp_path: Path,
    ) -> None:
        config, stop = self._configure(tmp_path)
        loop = build_loop(tmp_path, name="rearm", config=config)
        stop.touch()
        await loop.tick()
        assert loop.halted_by_kill_file

        stop.unlink()
        await loop.start()
        try:
            assert loop.is_running
            assert not loop.halted_by_kill_file  # the stale halt is cleared
        finally:
            await loop.stop()

    @pytest.mark.asyncio
    async def test_running_loop_exits_promptly(self, tmp_path: Path) -> None:
        config, stop = self._configure(tmp_path)
        config.consciousness.min_tick_rate = 0.01
        config.consciousness.max_tick_rate = 0.05
        loop = build_loop(tmp_path, name="exit", config=config)

        await loop.start()
        assert loop.is_running
        stop.write_text("halt now")

        for _ in range(100):
            await asyncio.sleep(0.05)
            if loop._task is not None and loop._task.done():
                break

        assert loop._task is not None and loop._task.done()
        assert loop.halted_by_kill_file
        await loop.stop()

    @pytest.mark.asyncio
    async def test_halt_stops_the_background_mind(self, tmp_path: Path) -> None:
        config, stop = self._configure(tmp_path)
        config.background.enabled = True
        config.background.start_delay = 0.01
        config.background.cycle_interval = 3600.0
        loop = build_loop(tmp_path, name="bg", config=config)
        # build_loop disables the background mind by default; re-enable it here.
        loop._background._config.enabled = True

        await loop.start()
        assert loop.background_mind is not None and loop.background_mind.is_running

        stop.touch()
        await loop.tick()

        assert not loop.background_mind.is_running
        await loop.stop()

    @pytest.mark.asyncio
    async def test_disabled_kill_file_is_ignored(self, tmp_path: Path) -> None:
        stop = tmp_path / "STOP"
        stop.touch()
        config = PrometheusConfig()
        config.safety = SafetyConfig(
            kill_file_path=str(stop), kill_file_enabled=False,
        )
        loop = build_loop(tmp_path, name="ignored", config=config)
        await loop.tick()

        assert not loop.halted_by_kill_file
        assert loop._tick_number == 1

    @pytest.mark.asyncio
    async def test_default_path_is_data_stop(self) -> None:
        """`touch data/STOP` is the documented brake."""
        assert PrometheusConfig().safety.kill_file_path == "data/STOP"


# ── Outbound audit ───────────────────────────────────────────────────────────


class TestOutboundAudit:
    """Every outbound request is recorded before it leaves."""

    @pytest.mark.asyncio
    async def test_web_fetch_audits_before_the_request(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sink = RecordingSink()
        tool = WebFetchTool(event_logger=sink)

        async def boom(*args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(httpx.AsyncClient, "get", boom)
        result = await tool.execute(url="https://example.com/article")

        # The request failed — and is still in the audit, which is the point.
        assert not result.success
        assert sink.requests == [{
            "tool": "web_fetch",
            "url": "https://example.com/article",
            "method": "GET",
            "data": {},
        }]

    @pytest.mark.asyncio
    async def test_web_fetch_audits_the_normalized_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bare host is audited as the URL actually requested."""
        sink = RecordingSink()
        tool = WebFetchTool(event_logger=sink)

        async def boom(*args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(httpx.AsyncClient, "get", boom)
        await tool.execute(url="example.com/page")
        assert sink.requests[0]["url"] == "https://example.com/page"

    @pytest.mark.asyncio
    async def test_web_fetch_without_url_makes_no_request(self) -> None:
        sink = RecordingSink()
        assert not (await WebFetchTool(event_logger=sink).execute()).success
        assert sink.requests == []

    @pytest.mark.asyncio
    async def test_api_call_audits_method_and_url(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sink = RecordingSink()
        tool = APICallerTool(event_logger=sink)

        async def boom(*args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(httpx.AsyncClient, "post", boom)
        await tool.execute(
            url="https://api.example.com/v1/items", method="POST", body="{}",
            headers={"Authorization": "secret"},
        )

        assert len(sink.requests) == 1
        assert sink.requests[0]["method"] == "POST"
        assert sink.requests[0]["url"] == "https://api.example.com/v1/items"
        # Credentials never enter the audit payload.
        assert "secret" not in json.dumps(sink.requests[0])

    @pytest.mark.asyncio
    async def test_api_call_blocked_by_allowlist_makes_no_request(self) -> None:
        sink = RecordingSink()
        tool = APICallerTool(allowed_domains=["example.com"], event_logger=sink)
        result = await tool.execute(url="https://evil.test/api")
        assert not result.success
        assert sink.requests == []  # nothing left the box, so nothing is audited

    @pytest.mark.asyncio
    async def test_web_search_audits_each_provider_attempt(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sink = RecordingSink()
        tool = WebSearchTool(brave_api_key="key", event_logger=sink)

        async def boom(*args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("refused")

        def ddg_boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no library")

        monkeypatch.setattr(httpx.AsyncClient, "get", boom)
        monkeypatch.setattr(
            "prometheus.tools.web_search.WebSearchTool._ddg_search", ddg_boom,
        )
        await tool.execute(query="fractal rendering")

        providers = [r["data"].get("provider") for r in sink.requests]
        assert providers == ["brave", "duckduckgo_instant"]
        assert sink.requests[0]["url"] == BRAVE_SEARCH_URL

    @pytest.mark.asyncio
    async def test_audit_survives_a_failing_sink(self) -> None:
        """A broken audit must never break the entity's tools."""
        await audit_net_request(
            ExplodingSink(), tool="web_fetch", url="https://example.com",
        )

    @pytest.mark.asyncio
    async def test_audit_without_a_sink_is_a_noop(self) -> None:
        await audit_net_request(None, tool="web_fetch", url="https://example.com")

    @pytest.mark.asyncio
    async def test_event_logger_writes_net_request(self, tmp_path: Path) -> None:
        path = tmp_path / "events.jsonl"
        logger = EventLogger(log_path=str(path))
        await logger.log_net_request(
            tool="web_fetch",
            url="https://en.wikipedia.org/wiki/Fractal?x=1",
            method="GET",
        )
        await logger.close()

        entries = events_of(path, "net_request")
        assert len(entries) == 1
        assert entries[0]["data"]["url"] == "https://en.wikipedia.org/wiki/Fractal?x=1"
        assert entries[0]["data"]["host"] == "en.wikipedia.org"
        assert entries[0]["data"]["tool"] == "web_fetch"

    @pytest.mark.asyncio
    async def test_app_wires_the_audit_into_every_network_tool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A network tool registered without the sink is a hole in the audit."""
        monkeypatch.chdir(tmp_path)
        config = PrometheusConfig()
        config.background.enabled = False
        config.consciousness.min_tick_rate = 5.0
        config.consciousness.max_tick_rate = 5.0
        app = PrometheusApp(config)
        monkeypatch.setattr(
            "prometheus.api.server.create_provider", lambda cfg: ActingLLM(),
        )

        await app._startup()
        try:
            registry = app.consciousness._tools
            for name in ("web_search", "web_fetch", "api_call"):
                tool = registry.get(name)
                assert tool is not None, f"{name} is not registered"
                assert tool._event_logger is app.event_logger, (
                    f"{name} would make unaudited outbound requests"
                )
        finally:
            await app._shutdown()


# ── Goal review mode, end to end through the API ─────────────────────────────


class TestReviewModeEndToEnd:
    """Phase 2 built review mode; Phase 5 verifies it through its endpoints."""

    @pytest.fixture
    def loop(self, tmp_path: Path) -> ConsciousnessLoop:
        config = PrometheusConfig()
        config.goals.review_mode = True
        return build_loop(tmp_path, name="review", config=config)

    @pytest.fixture
    def client(self, loop: ConsciousnessLoop) -> TestClient:
        app = FastAPI()
        app.include_router(router, prefix="/api")
        prometheus = MagicMock()
        prometheus.consciousness = loop
        prometheus.config = loop._config
        app.state.prometheus = prometheus
        return TestClient(app)

    async def _spawn(self, loop: ConsciousnessLoop) -> Goal:
        goal = await loop.goal_system.maybe_spawn_goal(
            tick_number=1,
            drives=make_drives(novelty=0.9),
            thought_content="I want to understand my own drive curves.",
            available_tools=["web_search"],
        )
        assert goal is not None
        return goal

    @pytest.mark.asyncio
    async def test_full_approval_cycle(
        self, loop: ConsciousnessLoop, client: TestClient,
    ) -> None:
        goal = await self._spawn(loop)
        assert goal.status == GoalStatus.PENDING

        listing = client.get("/api/goals").json()
        assert listing["review_mode"] is True
        assert listing["count"] == 1
        assert listing["goals"][0]["status"] == GoalStatus.PENDING

        pending = client.get("/api/goals?status=pending").json()
        assert [g["id"] for g in pending["goals"]] == [goal.id]

        # A pending goal shapes nothing: it is not selectable.
        assert await loop.goal_system.select_goal(2, make_drives(novelty=0.9)) is None

        approved = client.post(f"/api/goals/{goal.id}/approve").json()
        assert approved["status"] == "ok"
        assert approved["goal"]["status"] == GoalStatus.ACTIVE

        # …and once approved it is selected and shapes the tick.
        selected = await loop.goal_system.select_goal(3, make_drives(novelty=0.9))
        assert selected is not None and selected.id == goal.id
        assert client.get("/api/goals").json()["active_goal_id"] == goal.id

        detail = client.get(f"/api/goals/{goal.id}").json()["goal"]
        assert detail["status"] == GoalStatus.ACTIVE
        assert detail["times_selected"] == 1

    @pytest.mark.asyncio
    async def test_rejection_cycle(
        self, loop: ConsciousnessLoop, client: TestClient,
    ) -> None:
        goal = await self._spawn(loop)

        rejected = client.post(f"/api/goals/{goal.id}/reject").json()
        assert rejected["status"] == "ok"
        assert rejected["goal"]["status"] == GoalStatus.ABANDONED

        assert await loop.goal_system.select_goal(2, make_drives(novelty=0.9)) is None
        assert client.get("/api/goals?status=pending").json()["count"] == 0

    @pytest.mark.asyncio
    async def test_double_approval_is_refused(
        self, loop: ConsciousnessLoop, client: TestClient,
    ) -> None:
        goal = await self._spawn(loop)
        assert client.post(f"/api/goals/{goal.id}/approve").json()["status"] == "ok"
        second = client.post(f"/api/goals/{goal.id}/approve").json()
        assert second["status"] == "error"

    @pytest.mark.asyncio
    async def test_unknown_goal_is_refused(self, client: TestClient) -> None:
        assert client.post("/api/goals/nope/approve").json()["status"] == "error"
        assert client.post("/api/goals/nope/reject").json()["status"] == "error"

    @pytest.mark.asyncio
    async def test_review_decisions_are_audited(
        self, loop: ConsciousnessLoop, client: TestClient, tmp_path: Path,
    ) -> None:
        goal = await self._spawn(loop)
        client.post(f"/api/goals/{goal.id}/approve")

        changes = events_of(tmp_path / "events-review.jsonl", "goal.status_changed")
        assert changes, "an approval must leave an audit trail"
        assert changes[-1]["data"]["goal_id"] == goal.id
        assert changes[-1]["state_after"]["status"] == GoalStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_pending_goals_hold_a_slot(
        self, loop: ConsciousnessLoop, client: TestClient,
    ) -> None:
        """Review mode must not turn the operator's brake into a spawn amplifier."""
        loop._config.goals.spawn_cooldown_ticks = 0
        for tick in range(5):
            await loop.goal_system.maybe_spawn_goal(
                tick_number=tick + 1,
                drives=make_drives(novelty=0.9),
                thought_content="another idea",
                available_tools=["web_search"],
            )
        listing = client.get("/api/goals").json()
        assert listing["count"] <= loop._config.goals.max_active_goals


# ── Safety endpoint ──────────────────────────────────────────────────────────


class TestSafetyEndpoint:
    """`GET /api/safety` — how an operator tells 'stopped' from 'crashed'."""

    @pytest.fixture
    def client(self, tmp_path: Path) -> TestClient:
        stop = tmp_path / "STOP"
        config = PrometheusConfig()
        config.safety = SafetyConfig(
            max_actions_per_hour=2, kill_file_path=str(stop),
        )
        loop = build_loop(tmp_path, name="endpoint", config=config)
        app = FastAPI()
        app.include_router(router, prefix="/api")
        prometheus = MagicMock()
        prometheus.consciousness = loop
        prometheus.config = config
        app.state.prometheus = prometheus
        client = TestClient(app)
        client.loop = loop  # type: ignore[attr-defined]
        client.stop_file = stop  # type: ignore[attr-defined]
        return client

    def test_reports_the_rails(self, client: TestClient) -> None:
        data = client.get("/api/safety").json()
        assert data["rate_limit"]["max_actions"] == 2
        assert data["rate_limit"]["actions_in_window"] == 0
        assert data["kill_file"]["enabled"] is True
        assert data["kill_file"]["present"] is False
        assert data["halted_by_kill_file"] is False

    def test_reports_spent_budget(self, client: TestClient) -> None:
        client.loop.rate_limiter.record("shell")  # type: ignore[attr-defined]
        data = client.get("/api/safety").json()
        assert data["rate_limit"]["actions_in_window"] == 1
        assert data["rate_limit"]["remaining"] == 1

    def test_reports_a_pulled_brake(self, client: TestClient) -> None:
        client.stop_file.write_text("maintenance")  # type: ignore[attr-defined]
        data = client.get("/api/safety").json()
        assert data["kill_file"]["present"] is True
        assert data["kill_file"]["note"] == "maintenance"

    def test_uninitialized_loop(self) -> None:
        app = FastAPI()
        app.include_router(router, prefix="/api")
        prometheus = MagicMock()
        prometheus.consciousness = None
        app.state.prometheus = prometheus
        assert "error" in TestClient(app).get("/api/safety").json()


# ── Containment ──────────────────────────────────────────────────────────────


NETWORKING_MODULES = frozenset(
    {"httpx", "requests", "socket", "urllib", "aiohttp", "subprocess"},
)


class TestContainment:
    """Phase 5 adds rails, never reach."""

    def _module(self, relative: str) -> ast.Module:
        path = Path(__file__).resolve().parents[1] / relative
        return ast.parse(path.read_text())

    def _imports(self, tree: ast.Module) -> set[str]:
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        return names

    def _url_literals(self, tree: ast.Module) -> set[str]:
        docstrings = {
            ast.get_docstring(node, clean=False)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef))
        }
        return {
            url
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value not in docstrings
            for url in re.findall(r"https?://\S+", node.value)
        }

    def test_safety_module_opens_no_connections(self) -> None:
        """The rails are local: a file and a deque. No network, no subprocess."""
        tree = self._module("prometheus/core/safety.py")
        assert not self._imports(tree) & NETWORKING_MODULES
        assert not self._url_literals(tree)

    def test_audit_adds_no_destinations(self) -> None:
        """Auditing observes egress; it must not create any."""
        tree = self._module("prometheus/tools/audit.py")
        assert not self._imports(tree) & NETWORKING_MODULES
        assert not self._url_literals(tree)

    def test_search_urls_are_only_the_known_providers(self) -> None:
        """Naming the search endpoints must not smuggle in new ones."""
        urls = self._url_literals(self._module("prometheus/tools/web_search.py"))
        assert urls == {
            BRAVE_SEARCH_URL,
            "https://api.duckduckgo.com/",
            "https://duckduckgo.com/",
        }, urls

