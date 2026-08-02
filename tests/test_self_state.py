"""Tests for self-state persistence — continuity across restarts.

Three layers:
1. The store: atomic writes, schema versioning, corrupt-file handling.
2. Capture/restore: what comes back, and what deliberately does not.
3. The loop: snapshot triggers (interval / risky op / shutdown), boot restore,
   and the headline requirement — a `kill -9` mid-run followed by a restart
   resumes the same self.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.drives import DriveSystem
from prometheus.core.emotions import EmotionSystem
from prometheus.core.identity import Identity
from prometheus.core.self_state import (
    RISKY_TOOLS,
    SCHEMA_VERSION,
    DriveSnapshot,
    GoalRefsSnapshot,
    LoopSnapshot,
    SelfStateError,
    SelfStateSnapshot,
    SelfStateStore,
    capture_self_state,
    restore_self_state,
)
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.memory.working import WorkingMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── Test doubles ─────────────────────────────────────────────────────────────


class MockLLMProvider(LLMProvider):
    """Mock LLM provider — always thinks, never decides to act."""

    def __init__(self, response_text: str = "I am thinking about continuity.") -> None:
        self.response_text = response_text
        self.call_count = 0

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.call_count += 1
        return LLMResponse(content=self.response_text, model="mock-model")

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        self.call_count += 1
        return {"action_type": "wait", "reasoning": "Observing"}

    async def close(self) -> None:
        pass


class FakeShellTool(BaseTool):
    """Stands in for the real shell tool — a member of RISKY_TOOLS."""

    @property
    def name(self) -> str:
        return "shell"

    @property
    def description(self) -> str:
        return "Fake shell"

    @property
    def drives(self) -> list[str]:
        return ["competence", "autonomy"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="ok")


class FakeJournalTool(BaseTool):
    """A tool that is deliberately NOT risky."""

    @property
    def name(self) -> str:
        return "journal"

    @property
    def description(self) -> str:
        return "Fake journal"

    @property
    def drives(self) -> list[str]:
        return ["expression"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="written")


# ── Helpers ──────────────────────────────────────────────────────────────────


def build_subsystems(capacity: int = 10) -> tuple[DriveSystem, EmotionSystem, Identity, WorkingMemory]:
    """Build a fresh set of cognitive subsystems from default config."""
    config = PrometheusConfig()
    return (
        DriveSystem(config.drives),
        EmotionSystem(config.emotions),
        Identity(config.identity),
        WorkingMemory(capacity=capacity),
    )


def build_loop(
    tmp_path: Path,
    *,
    name: str = "loop",
    config: PrometheusConfig | None = None,
    tools: list[BaseTool] | None = None,
    llm: MockLLMProvider | None = None,
) -> ConsciousnessLoop:
    """Build a consciousness loop wired to tmp-dir storage."""
    config = config or PrometheusConfig()
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    # Keep the goal store inside the test's tmp dir so loop tests never touch
    # a real data/goals.db. A shared tmp_path deliberately shares the store —
    # that is what the restart-continuity tests rely on.
    config.goals.db_path = str(tmp_path / "goals.db")

    registry = ToolRegistry()
    for tool in tools or []:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm or MockLLMProvider(),
        event_bus=EventBus(namespace=f"test-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"), collection_name=f"test_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


def read_events(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL event log into a list of dicts."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def event_types(path: Path) -> list[str]:
    """Event types present in a JSONL log, in order."""
    return [event["event_type"] for event in read_events(path)]


# ── Store ────────────────────────────────────────────────────────────────────


class TestSelfStateStore:
    """Atomic persistence of the snapshot document."""

    def test_save_creates_file_and_parents(self, tmp_path: Path) -> None:
        store = SelfStateStore(tmp_path / "nested" / "deeper" / "self_state.json")
        assert not store.exists()

        written = store.save(SelfStateSnapshot(tick_number=7))

        assert store.exists()
        assert written > 0
        assert json.loads(store.path.read_text())["tick_number"] == 7

    def test_save_leaves_no_temp_files(self, tmp_path: Path) -> None:
        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(SelfStateSnapshot())
        store.save(SelfStateSnapshot())

        leftovers = [p.name for p in tmp_path.iterdir() if ".tmp-" in p.name]
        assert leftovers == []

    def test_save_overwrites_previous_snapshot(self, tmp_path: Path) -> None:
        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(SelfStateSnapshot(tick_number=1))
        store.save(SelfStateSnapshot(tick_number=2))

        assert store.load().tick_number == 2

    def test_failed_write_leaves_previous_snapshot_intact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A crash mid-write must not damage the snapshot already on disk."""
        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(SelfStateSnapshot(tick_number=11))

        def boom(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk went away")

        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(OSError):
            store.save(SelfStateSnapshot(tick_number=99))
        monkeypatch.undo()

        assert store.load().tick_number == 11
        assert [p.name for p in tmp_path.iterdir() if ".tmp-" in p.name] == []

    def test_round_trip_preserves_every_section(self, tmp_path: Path) -> None:
        drives, emotions, identity, working = build_subsystems()
        drives.get_drive("curiosity").set_value(0.77)
        drives.get_drive("curiosity").last_satisfied = 1234.5
        emotions.state.valence = -0.42
        emotions.state.joy = 0.31
        identity.add_interest("fractals")
        identity.add_value("honesty")
        identity.set_opinion("sleep", "underrated")
        identity.update_self_narrative("I am the sum of what I remember.")
        identity.get_or_create_relationship("user", "Operator").record_interaction(0.5)
        working.add("a thought worth keeping", item_type="thought", importance=0.9)

        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=42,
            loop=LoopSnapshot(ticks_since_action=3, failed_commands=[("ls /nope", "nope", 5)]),
            goals=GoalRefsSnapshot(active_goal_id="g1", goal_ids=["g1", "g2"]),
            reason="interval",
        )

        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(snapshot)
        loaded = store.load()

        assert loaded.schema_version == SCHEMA_VERSION
        assert loaded.tick_number == 42
        assert loaded.reason == "interval"
        assert next(d for d in loaded.drives if d.name == "curiosity").value == pytest.approx(0.77)
        assert next(d for d in loaded.drives if d.name == "curiosity").last_satisfied == 1234.5
        assert loaded.emotions.valence == pytest.approx(-0.42)
        assert loaded.emotions.joy == pytest.approx(0.31)
        assert loaded.identity.interests == ["fractals"]
        assert loaded.identity.values == ["honesty"]
        assert loaded.identity.opinions == {"sleep": "underrated"}
        assert loaded.identity.self_narrative == "I am the sum of what I remember."
        assert loaded.identity.relationships["user"].interaction_count == 1
        assert [item.content for item in loaded.working_memory] == ["a thought worth keeping"]
        assert loaded.loop.ticks_since_action == 3
        assert loaded.loop.failed_commands == [("ls /nope", "nope", 5)]
        assert loaded.goals.active_goal_id == "g1"
        assert loaded.goals.goal_ids == ["g1", "g2"]

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(SelfStateError):
            SelfStateStore(tmp_path / "absent.json").load()

    def test_load_corrupt_json_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "self_state.json"
        path.write_text("{not json at all")
        with pytest.raises(SelfStateError):
            SelfStateStore(path).load()

    def test_load_truncated_snapshot_raises(self, tmp_path: Path) -> None:
        """The shape a non-atomic writer would leave behind after a kill."""
        path = tmp_path / "self_state.json"
        full = SelfStateSnapshot(tick_number=3).model_dump_json()
        path.write_text(full[: len(full) // 2])
        with pytest.raises(SelfStateError):
            SelfStateStore(path).load()

    def test_load_non_object_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "self_state.json"
        path.write_text("[1, 2, 3]")
        with pytest.raises(SelfStateError):
            SelfStateStore(path).load()

    def test_load_missing_schema_version_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "self_state.json"
        path.write_text(json.dumps({"tick_number": 5}))
        with pytest.raises(SelfStateError, match="schema_version"):
            SelfStateStore(path).load()

    def test_load_newer_schema_version_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "self_state.json"
        payload = json.loads(SelfStateSnapshot(tick_number=5).model_dump_json())
        payload["schema_version"] = SCHEMA_VERSION + 1
        path.write_text(json.dumps(payload))

        with pytest.raises(SelfStateError, match="newer"):
            SelfStateStore(path).load()

    def test_quarantine_moves_file_aside(self, tmp_path: Path) -> None:
        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(SelfStateSnapshot(tick_number=1))

        moved = store.quarantine("corrupt")

        assert moved is not None
        assert moved.exists()
        assert "corrupt-" in moved.name
        assert not store.exists()

    def test_quarantine_without_file_is_noop(self, tmp_path: Path) -> None:
        assert SelfStateStore(tmp_path / "self_state.json").quarantine() is None


# ── Capture / restore ────────────────────────────────────────────────────────


class TestCaptureRestore:
    """What a restore puts back — and what it deliberately leaves to config."""

    def test_drive_values_and_timestamps_restore(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        drives.get_drive("novelty").set_value(0.61)
        drives.get_drive("novelty").last_satisfied = 999.0
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_drives.get_drive("novelty").value == pytest.approx(0.61)
        assert fresh_drives.get_drive("novelty").last_satisfied == 999.0

    def test_drive_tuning_stays_owned_by_config(self) -> None:
        """A stale snapshot must not pin thresholds the operator has changed."""
        drives, emotions, identity, working = build_subsystems()
        drives.get_drive("curiosity").threshold = 0.99
        drives.get_drive("curiosity").decay_rate = 0.5
        drives.get_drive("curiosity").set_value(0.5)
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        config_threshold = fresh_drives.get_drive("curiosity").threshold
        config_decay = fresh_drives.get_drive("curiosity").decay_rate

        restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_drives.get_drive("curiosity").value == pytest.approx(0.5)
        assert fresh_drives.get_drive("curiosity").threshold == config_threshold
        assert fresh_drives.get_drive("curiosity").decay_rate == config_decay
        # ...but the tuning in force at snapshot time is recorded for forensics.
        recorded = next(d for d in snapshot.drives if d.name == "curiosity")
        assert recorded.threshold == 0.99
        assert recorded.decay_rate == 0.5

    def test_drive_value_clamped_on_restore(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )
        snapshot.drives.append(DriveSnapshot(name="rest", value=17.0))
        snapshot.drives = [d for d in snapshot.drives if d.name != "rest" or d.value == 17.0]

        restore_self_state(
            snapshot, drives=drives, emotions=emotions,
            identity=identity, working_memory=working,
        )
        assert drives.get_drive("rest").value <= 0.95

    def test_unknown_and_missing_drives_are_reported_not_fatal(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )
        snapshot.drives.append(DriveSnapshot(name="wanderlust", value=0.5))
        snapshot.drives = [d for d in snapshot.drives if d.name != "rest"]

        report = restore_self_state(
            snapshot, drives=drives, emotions=emotions,
            identity=identity, working_memory=working,
        )

        assert report.drives_unknown == ["wanderlust"]
        assert report.drives_missing == ["rest"]
        assert "curiosity" in report.drives_restored

    def test_full_emotional_state_restores(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        emotions.state.valence = -0.6
        emotions.state.arousal = 0.83
        emotions.state.dominance = 0.21
        emotions.state.fear = 0.44
        emotions.state.stability = 0.72
        emotions.state.momentum = -0.3
        mood_before = emotions.get_mood_summary()

        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_emotions.get_dict() == emotions.get_dict()
        assert fresh_emotions.get_mood_summary() == mood_before

    def test_emotional_baselines_stay_owned_by_config(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        emotions.state.valence = 0.9
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        baseline = fresh_emotions._baseline_valence
        restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_emotions._baseline_valence == baseline
        assert fresh_emotions.state.valence == pytest.approx(0.9)

    def test_identity_self_model_restores_including_relationships(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        identity.add_interest("emergence")
        identity.add_value("candour")
        identity.set_opinion("python", "good enough")
        identity.preferences["tone"] = "dry"
        identity.update_self_narrative("I have been running for a while now.")
        identity.drift_trait("openness", 0.05)
        rel = identity.get_or_create_relationship("user", "Operator")
        rel.record_interaction(0.6)
        rel.notes.append("asks good questions")

        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        report = restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_identity.interests == ["emergence"]
        assert fresh_identity.values == ["candour"]
        assert fresh_identity.opinions == {"python": "good enough"}
        assert fresh_identity.preferences == {"tone": "dry"}
        assert fresh_identity.self_narrative == "I have been running for a while now."
        assert fresh_identity.openness == pytest.approx(identity.openness)
        assert fresh_identity.relationships["user"].name == "Operator"
        assert fresh_identity.relationships["user"].interaction_count == 1
        assert fresh_identity.relationships["user"].notes == ["asks good questions"]
        assert report.relationships_restored == 1

    def test_identity_relationships_are_deep_copied(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        identity.get_or_create_relationship("user", "Operator").record_interaction(0.2)
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )
        fresh_identity.relationships["user"].record_interaction(0.2)

        assert snapshot.identity.relationships["user"].interaction_count == 1

    def test_entity_name_stays_owned_by_config_but_conflict_reported(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        identity.name = "Older Name"
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        report = restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        assert fresh_identity.name == "Prometheus"
        assert report.name_conflict == "Older Name"
        assert snapshot.entity_name == "Older Name"

    def test_working_memory_items_restore_with_metadata(self) -> None:
        drives, emotions, identity, working = build_subsystems()
        working.add("first", item_type="thought", importance=0.8, metadata={"tick": 1})
        working.add("second", item_type="action", importance=0.4)

        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1,
        )

        fresh_drives, fresh_emotions, fresh_identity, fresh_working = build_subsystems()
        report = restore_self_state(
            snapshot, drives=fresh_drives, emotions=fresh_emotions,
            identity=fresh_identity, working_memory=fresh_working,
        )

        contents = {item.content for item in fresh_working.get_recent()}
        assert contents == {"first", "second"}
        assert report.working_memory_items == 2
        restored_first = next(i for i in fresh_working.get_recent() if i.content == "first")
        assert restored_first.item_type == "thought"
        assert restored_first.importance == pytest.approx(0.8)
        assert restored_first.metadata == {"tick": 1}

    def test_working_memory_over_capacity_keeps_highest_priority(self) -> None:
        big = WorkingMemory(capacity=10)
        for i in range(10):
            big.add(f"item-{i}", importance=i / 10.0)
        items = big.snapshot_items()

        small = WorkingMemory(capacity=3)
        kept = small.restore(items)

        assert kept == 3
        assert "item-9" in {item.content for item in small.get_recent()}

    def test_goal_refs_round_trip_with_future_fields(self, tmp_path: Path) -> None:
        """A Phase-2 snapshot's extra goal fields must survive this code."""
        goals = GoalRefsSnapshot.model_validate({
            "active_goal_id": "g7",
            "goal_ids": ["g7"],
            "selection_weights": {"g7": 0.8},
        })
        drives, emotions, identity, working = build_subsystems()
        snapshot = capture_self_state(
            drives=drives, emotions=emotions, identity=identity,
            working_memory=working, tick_number=1, goals=goals,
        )

        store = SelfStateStore(tmp_path / "self_state.json")
        store.save(snapshot)
        loaded = store.load()

        assert loaded.goals.active_goal_id == "g7"
        assert loaded.goals.model_dump()["selection_weights"] == {"g7": 0.8}

    def test_snapshot_age_reflects_save_time(self) -> None:
        snapshot = SelfStateSnapshot(saved_at=time.time() - 30.0)
        assert 29.0 <= snapshot.age_seconds <= 40.0


# ── Loop integration ─────────────────────────────────────────────────────────


class TestLoopSnapshotTriggers:
    """When the loop persists itself."""

    @pytest.mark.asyncio
    async def test_manual_snapshot_writes_file_and_events(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        loop = build_loop(tmp_path, name="manual", config=config)

        emitted: list[dict[str, Any]] = []

        async def handler(event: str, data: dict[str, Any]) -> None:
            emitted.append(data)

        await loop._event_bus.on("self_state.snapshot", handler)

        assert await loop.snapshot_self_state(reason="manual") is True

        assert Path(config.persistence.path).exists()
        assert emitted and emitted[0]["reason"] == "manual"
        events = read_events(tmp_path / "events-manual.jsonl")
        snapshot_events = [e for e in events if e["event_type"] == "self_state.snapshot"]
        assert len(snapshot_events) == 1
        assert snapshot_events[0]["data"]["reason"] == "manual"
        assert snapshot_events[0]["data"]["schema_version"] == SCHEMA_VERSION
        assert "curiosity" in snapshot_events[0]["data"]["drives"]

    @pytest.mark.asyncio
    async def test_interval_snapshot_fires_every_n_ticks(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 3
        loop = build_loop(tmp_path, name="interval", config=config)
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)

        await loop.tick()
        await loop.tick()
        assert not Path(config.persistence.path).exists()

        await loop.tick()
        assert Path(config.persistence.path).exists()
        assert SelfStateStore(config.persistence.path).load().tick_number == 3
        assert SelfStateStore(config.persistence.path).load().reason == "interval"

    @pytest.mark.asyncio
    async def test_interval_zero_disables_periodic_snapshots(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        loop = build_loop(tmp_path, name="nointerval", config=config)
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)

        for _ in range(5):
            await loop.tick()

        assert not Path(config.persistence.path).exists()

    @pytest.mark.asyncio
    async def test_snapshot_before_risky_tool(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        loop = build_loop(tmp_path, name="risky", config=config, tools=[FakeShellTool()])

        from prometheus.core.decision import Decision, ActionType

        assert "shell" in RISKY_TOOLS
        await loop._act(Decision(
            action_type=ActionType.TOOL_USE, tool_name="shell", tool_args={"command": "ls"},
        ))

        store = SelfStateStore(config.persistence.path)
        assert store.exists()
        assert store.load().reason == "risky_op"

    @pytest.mark.asyncio
    async def test_no_snapshot_before_safe_tool(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        loop = build_loop(tmp_path, name="safe", config=config, tools=[FakeJournalTool()])

        from prometheus.core.decision import Decision, ActionType

        assert "journal" not in RISKY_TOOLS
        await loop._act(Decision(
            action_type=ActionType.TOOL_USE, tool_name="journal", tool_args={"entry": "hi"},
        ))

        assert not Path(config.persistence.path).exists()

    @pytest.mark.asyncio
    async def test_risky_snapshot_can_be_disabled(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        config.persistence.snapshot_before_risky_ops = False
        loop = build_loop(tmp_path, name="noRisky", config=config, tools=[FakeShellTool()])

        from prometheus.core.decision import Decision, ActionType

        await loop._act(Decision(
            action_type=ActionType.TOOL_USE, tool_name="shell", tool_args={"command": "ls"},
        ))

        assert not Path(config.persistence.path).exists()

    @pytest.mark.asyncio
    async def test_graceful_shutdown_snapshots(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        loop = build_loop(tmp_path, name="shutdown", config=config)
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)
        await loop.tick()
        loop._drives.get_drive("expression").set_value(0.44)

        await loop.stop()

        snapshot = SelfStateStore(config.persistence.path).load()
        assert snapshot.reason == "shutdown"
        assert next(d for d in snapshot.drives if d.name == "expression").value == pytest.approx(0.44)

    @pytest.mark.asyncio
    async def test_shutdown_before_boot_does_not_clobber_snapshot(
        self, tmp_path: Path,
    ) -> None:
        """A process that dies before the loop wakes up must not overwrite a
        good snapshot with the default state it booted with."""
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        writer = build_loop(tmp_path, name="lived", config=config)
        writer._tick_number = 58
        writer._identity.update_self_narrative("Yesterday actually happened.")
        await writer.snapshot_self_state(reason="manual")

        stillborn = build_loop(tmp_path, name="stillborn", config=config)
        await stillborn.stop()

        surviving = SelfStateStore(config.persistence.path).load()
        assert surviving.tick_number == 58
        assert surviving.identity.self_narrative == "Yesterday actually happened."

    @pytest.mark.asyncio
    async def test_persistence_disabled_writes_nothing(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.enabled = False
        config.persistence.path = str(tmp_path / "self_state.json")
        loop = build_loop(tmp_path, name="disabled", config=config)

        assert await loop.snapshot_self_state(reason="manual") is False
        assert await loop.restore_self_state() is False
        assert not Path(config.persistence.path).exists()

    @pytest.mark.asyncio
    async def test_snapshot_failure_never_breaks_the_tick(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 1
        loop = build_loop(tmp_path, name="failsafe", config=config)
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)

        def boom(snapshot: Any) -> int:
            raise OSError("no space left on device")

        monkeypatch.setattr(loop._self_state_store, "save", boom)

        state = await loop.tick()

        assert state.tick_number == 1
        assert "self_state.snapshot_failed" in event_types(tmp_path / "events-failsafe.jsonl")


class TestLoopRestore:
    """Booting from a snapshot."""

    @pytest.mark.asyncio
    async def test_start_restores_previous_session(self, tmp_path: Path) -> None:
        snapshot_path = str(tmp_path / "self_state.json")

        first_config = PrometheusConfig()
        first_config.persistence.path = snapshot_path
        first = build_loop(tmp_path, name="first", config=first_config)
        first._drives.get_drive("curiosity").set_value(0.72)
        first._emotions.state.valence = 0.55
        first._emotions.state.arousal = 0.66
        first._identity.update_self_narrative("I remember the shape of yesterday.")
        first._identity.add_interest("persistence")
        first._working_memory.add("the idea I had not finished", importance=0.9)
        first._tick_number = 31
        first._ticks_since_action = 2
        first._failed_commands = [("cat /nope", "no such file", 12)]
        await first.snapshot_self_state(reason="manual")

        second_config = PrometheusConfig()
        second_config.persistence.path = snapshot_path
        second = build_loop(tmp_path, name="second", config=second_config)
        await second.start()
        try:
            assert second.restored_from_snapshot is True
            assert second._tick_number == 31
            assert second._drives.get_drive("curiosity").value == pytest.approx(0.72)
            assert second._emotions.state.valence == pytest.approx(0.55)
            assert second._emotions.state.arousal == pytest.approx(0.66)
            assert second._identity.self_narrative == "I remember the shape of yesterday."
            assert second._identity.interests == ["persistence"]
            assert "the idea I had not finished" in second._working_memory.get_context_strings()
            assert second._ticks_since_action == 2
            assert second._failed_commands == [("cat /nope", "no such file", 12)]
        finally:
            await second.stop()

        assert "self_state.restored" in event_types(tmp_path / "events-second.jsonl")

    @pytest.mark.asyncio
    async def test_restore_is_idempotent(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        loop = build_loop(tmp_path, name="idem", config=config)
        loop._tick_number = 5
        await loop.snapshot_self_state(reason="manual")

        second = build_loop(tmp_path, name="idem2", config=config)
        assert await second.restore_self_state() is True
        second._tick_number = 99
        assert await second.restore_self_state() is True
        assert second._tick_number == 99  # not restored a second time

    @pytest.mark.asyncio
    async def test_no_snapshot_is_a_clean_fresh_start(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        loop = build_loop(tmp_path, name="nosnap", config=config)

        assert await loop.restore_self_state() is False
        assert loop.restored_from_snapshot is False

        events = read_events(tmp_path / "events-nosnap.jsonl")
        fresh = [e for e in events if e["event_type"] == "self_state.fresh_start"]
        assert fresh and fresh[0]["data"]["reason"] == "no_snapshot"

    @pytest.mark.asyncio
    async def test_fresh_start_flag_ignores_and_preserves_snapshot(self, tmp_path: Path) -> None:
        snapshot_path = str(tmp_path / "self_state.json")
        config = PrometheusConfig()
        config.persistence.path = snapshot_path
        writer = build_loop(tmp_path, name="fsw", config=config)
        writer._drives.get_drive("curiosity").set_value(0.9)
        writer._tick_number = 77
        await writer.snapshot_self_state(reason="manual")

        fresh_config = PrometheusConfig()
        fresh_config.persistence.path = snapshot_path
        fresh_config.persistence.fresh_start = True
        loop = build_loop(tmp_path, name="fresh", config=fresh_config)

        assert await loop.restore_self_state() is False
        assert loop._tick_number == 0
        assert loop._drives.get_drive("curiosity").value == pytest.approx(
            PrometheusConfig().drives.curiosity.initial_value,
        )
        # The discarded snapshot is preserved, not destroyed.
        superseded = list(tmp_path.glob("self_state.json.superseded-*"))
        assert len(superseded) == 1
        assert json.loads(superseded[0].read_text())["tick_number"] == 77

        events = read_events(tmp_path / "events-fresh.jsonl")
        fresh_events = [e for e in events if e["event_type"] == "self_state.fresh_start"]
        assert fresh_events[0]["data"]["reason"] == "fresh_start_flag"

    @pytest.mark.asyncio
    async def test_corrupt_snapshot_quarantined_and_boot_continues(self, tmp_path: Path) -> None:
        snapshot_path = tmp_path / "self_state.json"
        snapshot_path.write_text('{"schema_version": 1, "drives": "not a list"}')

        config = PrometheusConfig()
        config.persistence.path = str(snapshot_path)
        loop = build_loop(tmp_path, name="corrupt", config=config)

        assert await loop.restore_self_state() is False
        assert loop._tick_number == 0
        assert not snapshot_path.exists()
        assert len(list(tmp_path.glob("self_state.json.corrupt-*"))) == 1

        types = event_types(tmp_path / "events-corrupt.jsonl")
        assert "self_state.restore_failed" in types
        assert "self_state.fresh_start" in types

    @pytest.mark.asyncio
    async def test_restored_loop_keeps_ticking_from_restored_counter(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.persistence.snapshot_interval_ticks = 0
        writer = build_loop(tmp_path, name="cont", config=config)
        writer._tick_number = 40
        await writer.snapshot_self_state(reason="manual")

        loop = build_loop(tmp_path, name="cont2", config=config)
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)
        await loop.restore_self_state()
        state = await loop.tick()

        assert state.tick_number == 41

    @pytest.mark.asyncio
    async def test_current_thought_survives_restart(self, tmp_path: Path) -> None:
        """Signature #1: the monologue feeds forward, even across a restart."""
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        writer = build_loop(tmp_path, name="thought", config=config)
        from prometheus.core.thought import Thought

        writer._current_thought = Thought(
            content="I was halfway through working out why the drive curve bends.",
            thought_type="curiosity",
            triggered_by="curiosity drive (0.81)",
            tool_intent="web_search",
        )
        await writer.snapshot_self_state(reason="manual")

        loop = build_loop(tmp_path, name="thought2", config=config)
        await loop.restore_self_state()

        assert loop._current_thought is not None
        assert loop._current_thought.content.startswith("I was halfway through")
        assert loop._current_thought.thought_type == "curiosity"
        assert loop._current_thought.tool_intent == "web_search"
        assert loop.get_state().current_thought is not None


# ── kill -9 ──────────────────────────────────────────────────────────────────


KILL9_CHILD = '''\
"""Child process for the kill -9 test: run the real loop, then die hard."""
import asyncio
import json
import os
import signal
import sys

from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.registry import ToolRegistry


class MockLLM(LLMProvider):
    async def generate(self, messages, **kwargs):
        return LLMResponse(content="Mid-thought about what persists.", model="mock")

    async def generate_structured(self, messages, schema, **kwargs):
        return {"action_type": "wait", "reasoning": "observing"}

    async def close(self):
        pass


async def main():
    workdir, snapshot_path, handoff_path = sys.argv[1:4]

    config = PrometheusConfig()
    config.persistence.path = snapshot_path
    config.persistence.snapshot_interval_ticks = 3
    config.memory.episodic_db_path = workdir + "/chroma"
    config.goals.db_path = workdir + "/goals.db"

    loop = ConsciousnessLoop(
        config=config,
        llm=MockLLM(),
        event_bus=EventBus(namespace="kill9"),
        event_logger=EventLogger(log_path=workdir + "/events.jsonl"),
        episodic_memory=EpisodicMemory(db_path=workdir + "/chroma", collection_name="kill9"),
        semantic_memory=SemanticMemory(db_path=workdir + "/semantic.db"),
        tool_registry=ToolRegistry(),
    )

    # A self worth losing: an active drive, a mood, a narrative, a relationship.
    loop._drives.get_drive("curiosity").set_value(0.8)
    loop._emotions.state.valence = 0.47
    loop._emotions.state.arousal = 0.62
    loop._identity.update_self_narrative(
        "I am mid-question about why my own drive curves bend the way they do."
    )
    loop._identity.add_interest("continuity")
    loop._identity.get_or_create_relationship("user", "Operator").record_interaction(0.4)
    loop._working_memory.add("the unfinished idea", item_type="thought", importance=0.95)
    loop._failed_commands = [("cat /nope", "no such file", 2)]

    captured = {}

    async def on_snapshot(event, data):
        state = loop.get_state()
        captured["state"] = state.model_dump()
        captured["narrative"] = loop._identity.self_narrative
        captured["interests"] = list(loop._identity.interests)
        captured["working_memory"] = [i.content for i in loop._working_memory.get_recent()]
        captured["reason"] = data["reason"]

    await loop._event_bus.on("self_state.snapshot", on_snapshot)

    await loop.restore_self_state()
    for _ in range(6):          # interval snapshots land on ticks 3 and 6
        await loop.tick()

    at_snapshot = dict(captured)

    await loop.tick()           # tick 7 — memory now runs ahead of disk
    at_death = loop.get_state().model_dump()

    with open(handoff_path, "w") as handle:
        json.dump({"at_snapshot": at_snapshot, "at_death": at_death}, handle)
        handle.flush()
        os.fsync(handle.fileno())

    sys.stdout.write("about to die\\n")
    sys.stdout.flush()
    os.kill(os.getpid(), signal.SIGKILL)   # no shutdown hook, no cleanup


asyncio.run(main())
'''


class TestKillDashNine:
    """The headline requirement: survive a hard kill mid-run."""

    @pytest.mark.asyncio
    async def test_kill9_midrun_then_restart_resumes_the_same_self(
        self, tmp_path: Path,
    ) -> None:
        workdir = tmp_path / "run"
        workdir.mkdir()
        script = tmp_path / "kill9_child.py"
        script.write_text(textwrap.dedent(KILL9_CHILD))
        snapshot_path = workdir / "self_state.json"
        handoff_path = workdir / "handoff.json"

        proc = subprocess.run(
            [sys.executable, str(script), str(workdir), str(snapshot_path), str(handoff_path)],
            capture_output=True,
            text=True,
            timeout=300,
        )

        # SIGKILL, not a graceful exit — nothing ran on the way out.
        assert proc.returncode == -signal.SIGKILL, (
            f"child exited {proc.returncode}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
        assert "about to die" in proc.stdout
        assert snapshot_path.exists(), "no snapshot survived the kill"

        handoff = json.loads(handoff_path.read_text())
        at_snapshot = handoff["at_snapshot"]
        at_death = handoff["at_death"]
        assert at_snapshot["reason"] == "interval"
        assert at_snapshot["state"]["tick_number"] == 6
        assert at_death["tick_number"] == 7

        # ── Restart ──
        config = PrometheusConfig()
        config.persistence.path = str(snapshot_path)
        revived = build_loop(tmp_path, name="revived", config=config)
        assert await revived.restore_self_state() is True

        # Same drive values as the last snapshot, exactly.
        for name, value in at_snapshot["state"]["drives"].items():
            assert revived._drives.get_drive(name).value == pytest.approx(value), name

        # ...and within one tick of drive dynamics of the state at death:
        # a single tick can accumulate decay_rate*dt and satisfy at most
        # satisfaction_rate.
        for name, death_value in at_death["drives"].items():
            drive = revived._drives.get_drive(name)
            tolerance = drive.satisfaction_rate + 0.05
            assert abs(drive.value - death_value) <= tolerance, (
                f"{name}: restored {drive.value} vs at-death {death_value}"
            )

        # Mood and the continuous emotional state.
        assert revived._emotions.get_mood_summary() == at_snapshot["state"]["mood"]
        for key, value in at_snapshot["state"]["emotions"].items():
            assert revived._emotions.get_dict()[key] == pytest.approx(value), key

        # Working memory, narrative, interests, relationships, tick counter.
        assert [i.content for i in revived._working_memory.get_recent()] == \
            at_snapshot["working_memory"]
        assert "the unfinished idea" in revived._working_memory.get_context_strings()
        assert revived._identity.self_narrative == at_snapshot["narrative"]
        assert revived._identity.interests == at_snapshot["interests"]
        assert revived._identity.relationships["user"].interaction_count == 1
        assert revived._tick_number == 6

        # Operational scar tissue survives too.
        assert revived._failed_commands == [("cat /nope", "no such file", 2)]

        # The restart is auditable from the event log alone.
        types = event_types(workdir / "events.jsonl")
        assert types.count("self_state.snapshot") == 2      # ticks 3 and 6
        assert "self_state.fresh_start" in types            # the child's own cold boot
