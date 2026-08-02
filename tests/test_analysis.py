"""Tests for `prometheus.analysis` and the `prometheus analyze` CLI (Phase 6).

Two kinds of coverage here:

- **Synthetic logs** — hand-built events with known answers, so every statistic
  the phase asks for is asserted against a number computed by hand rather than
  by the code under test.
- **A real log** — a live `ConsciousnessLoop` is ticked against a mock LLM and
  its own event log is then analyzed, which is what stops the analysis and the
  logger from drifting apart the next time a field is renamed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import (
    FORCED_PARSE_PATH,
    RunAnalysis,
    analyze_events,
    analyze_file,
    format_report,
    iter_events,
    parse_duration,
    parse_timestamp,
    sparkline,
)
from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry


# ── Synthetic log construction ───────────────────────────────────────────────


BASE_TIME = 1_760_000_000.0


def iso(offset: float) -> str:
    """ISO-8601 timestamp `offset` seconds into the synthetic run."""
    return datetime.fromtimestamp(BASE_TIME + offset, tz=timezone.utc).isoformat()


def tick_event(
    tick: int,
    offset: float,
    *,
    parse_path: str | None = "structured",
    action: str | None = "tool_use",
    tool: str | None = "web_search",
    tool_success: bool | None = True,
    goal_id: str | None = "goal-1",
    drives: dict[str, float] | None = None,
    valence: float = 0.2,
    arousal: float = 0.4,
    dominance: float = 0.5,
    mood: str = "contemplative",
    trigger: str = "drive",
    result: str | None = None,
) -> dict[str, Any]:
    """One `consciousness.tick` event shaped exactly like the logger writes it."""
    drives = drives or {"curiosity": 0.5, "novelty": 0.4}
    decision = None
    if parse_path is not None or action is not None:
        decision = {
            "action_type": action,
            "tool_name": tool,
            "tool_args": {},
            "reasoning": "because",
            "confidence": 0.8,
            "goal_id": goal_id,
            "parse_path": parse_path,
            "raw_output": None,
        }
    return {
        "timestamp": iso(offset),
        "event_type": "consciousness.tick",
        "entity_id": "default",
        "data": {
            "tick_number": tick,
            "thought": "thinking",
            "action": action,
            "result": result,
            "decision": decision,
            "parse_path": parse_path,
            "circuit_breaker_forced": parse_path == FORCED_PARSE_PATH,
            "drives": drives,
            "goal_id": goal_id,
            "tool_name": tool,
            "tool_success": tool_success,
        },
        "state_after": {
            "tick_number": tick,
            "timestamp": BASE_TIME + offset,
            "drives": drives,
            "emotions": {
                "valence": valence,
                "arousal": arousal,
                "dominance": dominance,
                "joy": 0.3,
                "curiosity_affect": 0.6,
            },
            "mood": mood,
        },
        "trigger": trigger,
    }


def plain_event(
    event_type: str,
    offset: float,
    data: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Any non-tick event."""
    return {
        "timestamp": iso(offset),
        "event_type": event_type,
        "entity_id": "default",
        "data": data or {},
        **extra,
    }


@pytest.fixture
def synthetic_events() -> list[dict[str, Any]]:
    """A small run with hand-countable statistics.

    9 ticks, 8 of which decided: 4 structured, 2 circuit_breaker_forced,
    1 heuristic, 1 rate_limited_rest. 7 decisions carry a goal, 1 does not.
    5 tool uses, 2 of which failed.
    """
    events: list[dict[str, Any]] = [
        plain_event("self_state.fresh_start", 0, {"reason": "no_snapshot"}),
        plain_event(
            "llm.health", 1,
            {"provider": "vllm", "model": "qwen", "ok": True},
            outcome="ok",
        ),
        plain_event(
            "drive.threshold_crossed", 5,
            {"drive": "curiosity", "value": 0.72, "threshold": 0.7},
        ),
        tick_event(1, 10, drives={"curiosity": 0.72, "novelty": 0.30}, valence=0.10),
        tick_event(
            2, 40, parse_path="structured", tool="web_fetch", tool_success=False,
            drives={"curiosity": 0.40, "novelty": 0.35}, valence=-0.20,
            mood="pensive",
        ),
        tick_event(
            3, 70, parse_path=FORCED_PARSE_PATH, tool="shell", tool_success=True,
            drives={"curiosity": 0.45, "novelty": 0.55}, valence=0.05,
        ),
        tick_event(
            4, 100, parse_path="heuristic", action="rest", tool=None,
            tool_success=None, goal_id=None,
            drives={"curiosity": 0.20, "novelty": 0.60}, valence=0.30,
            mood="delighted", trigger="idle",
        ),
        tick_event(
            5, 130, parse_path=None, action=None, tool=None, tool_success=None,
            goal_id=None, drives={"curiosity": 0.25, "novelty": 0.65},
            valence=0.15, trigger="idle",
        ),
        tick_event(
            6, 160, parse_path="structured", action="message", tool=None,
            tool_success=None, drives={"curiosity": 0.30, "novelty": 0.70},
            valence=0.25, trigger="message",
        ),
        tick_event(
            7, 190, parse_path=FORCED_PARSE_PATH, tool="web_search",
            tool_success=False, drives={"curiosity": 0.35, "novelty": 0.75},
            valence=-0.10,
        ),
        tick_event(
            8, 220, parse_path="rate_limited_rest", action="rest", tool=None,
            tool_success=None, drives={"curiosity": 0.40, "novelty": 0.80},
            valence=0.00,
        ),
        tick_event(
            9, 250, parse_path="structured", tool="journal", tool_success=True,
            goal_id="goal-2", drives={"curiosity": 0.45, "novelty": 0.20},
            valence=0.40, mood="excited",
        ),
        plain_event(
            "goal.spawned", 8, {"goal_id": "goal-1", "reason": "llm_structured"},
            state_after={"id": "goal-1", "status": "active", "origin": "llm_structured"},
        ),
        plain_event("goal.selected", 9, {"goal_id": "goal-1", "reason": "selection"}),
        plain_event("goal.progress", 45, {"goal_id": "goal-1", "reason": "action_outcome"}),
        plain_event(
            "goal.status_changed", 240, {"goal_id": "goal-1", "reason": "frustration"},
            state_before={"id": "goal-1", "status": "active"},
            state_after={"id": "goal-1", "status": "paused"},
        ),
        plain_event(
            "goal.spawned", 245, {"goal_id": "goal-2", "reason": "heuristic_fallback"},
            state_after={"id": "goal-2", "status": "active", "origin": "heuristic_fallback"},
        ),
        plain_event(
            "goal.spawn_suppressed", 250,
            {"goal_id": "goal-2", "reason": "duplicate_of_live_goal",
             "similarity": 0.83, "threshold": 0.6,
             "candidate": {"title": "Another fractal generator",
                           "origin": "llm_structured"}},
            state_after={"id": "goal-2", "status": "active"},
        ),
        plain_event(
            "net_request", 12,
            {"tool": "web_search", "method": "GET",
             "url": "https://api.search.brave.com/res/v1/web/search?q=x",
             "host": "api.search.brave.com", "provider": "brave"},
        ),
        plain_event(
            "net_request", 42,
            {"tool": "web_fetch", "method": "GET",
             "url": "https://example.com/article", "host": "example.com"},
        ),
        plain_event(
            "safety.rate_limited", 219,
            {"reason": "max_actions_per_window", "suppressed_tool": "web_search"},
        ),
        plain_event(
            "background.cycle", 100, {"reason": "cadence", "cycle": 1},
        ),
        plain_event(
            "background.dream", 101,
            {"reason": "llm_composed", "origin": "llm_composed",
             "outputs": {"content": "a dream", "themes": ["fractals"]}},
        ),
        plain_event(
            "background.consolidation", 102,
            {"reason": "llm_extracted", "origin": "llm_extracted",
             "outputs": {"concepts_added": 4, "relations_added": 2}},
        ),
        plain_event(
            "background.summary", 103,
            {"reason": "llm_summarized", "origin": "llm_summarized",
             "inputs": {"episode_count": 12}},
        ),
        plain_event(
            "background.identity_reflection", 104, {"reason": "cadence"},
        ),
        plain_event(
            "background.phase_failed", 105,
            {"reason": "consolidate", "phase": "consolidate", "error": "boom"},
        ),
        plain_event(
            "identity.interest_added", 106,
            {"field": "interests", "reason": "background_identity_reflection",
             "episode_ids": ["ep1", "ep2"]},
            state_before={"interests": []},
            state_after={"interests": ["fractals"]},
        ),
        plain_event(
            "identity.trait_drifted", 107,
            {"field": "openness", "reason": "background_identity_reflection",
             "episode_ids": ["ep1"]},
            state_before={"openness": 0.80},
            state_after={"openness": 0.82},
        ),
        plain_event("self_state.snapshot", 120, {"reason": "interval"}),
        plain_event("self_state.snapshot", 260, {"reason": "shutdown"}),
    ]
    return events


@pytest.fixture
def synthetic_log(tmp_path: Path, synthetic_events: list[dict[str, Any]]) -> Path:
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in synthetic_events) + "\n")
    return path


@pytest.fixture
def analysis(synthetic_events: list[dict[str, Any]]) -> RunAnalysis:
    return analyze_events(synthetic_events)


# ── Reading ──────────────────────────────────────────────────────────────────


class TestReading:
    """A bad log must degrade, never explode."""

    def test_reads_every_valid_line(self, synthetic_log: Path) -> None:
        assert len(list(iter_events(synthetic_log))) == 31

    def test_truncated_final_line_is_skipped_not_fatal(self, tmp_path: Path) -> None:
        path = tmp_path / "partial.jsonl"
        path.write_text(
            json.dumps(tick_event(1, 0)) + "\n" + '{"event_type": "consciousness.ti'
        )
        warnings: list[str] = []
        events = list(iter_events(path, on_error=warnings))
        assert len(events) == 1
        assert len(warnings) == 1
        assert "line 2" in warnings[0]

    def test_analyze_file_reports_unparseable_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "messy.jsonl"
        path.write_text(
            json.dumps(tick_event(1, 0)) + "\nnot json at all\n"
            + json.dumps(tick_event(2, 30)) + "\n"
        )
        result = analyze_file(path)
        assert result.meta.events_total == 2
        assert result.meta.events_unparseable == 1
        assert any("unparseable" in w for w in result.warnings)

    def test_empty_log_is_a_report_not_a_crash(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.jsonl"
        path.write_text("")
        result = analyze_file(path)
        assert result.meta.events_total == 0
        assert result.decisions.forced_action_rate is None
        assert "log contains no events" in result.warnings
        assert format_report(result)

    def test_timestamp_parsing(self) -> None:
        assert parse_timestamp("2025-01-01T00:00:00+00:00") == pytest.approx(1735689600.0)
        assert parse_timestamp("2025-01-01T00:00:00Z") == pytest.approx(1735689600.0)
        assert parse_timestamp(1735689600.0) == 1735689600.0
        assert parse_timestamp("not a time") is None
        assert parse_timestamp(None) is None

    def test_duration_parsing(self) -> None:
        assert parse_duration("90") == 90.0
        assert parse_duration("90s") == 90.0
        assert parse_duration("30m") == 1800.0
        assert parse_duration("4h") == 14400.0
        assert parse_duration("2d") == 172800.0
        with pytest.raises(ValueError):
            parse_duration("yesterday")


# ── The statistics the phase asks for ────────────────────────────────────────


class TestDecisionStats:
    """Decision counts by parse_path, and the headline KPI."""

    def test_counts_by_parse_path(self, analysis: RunAnalysis) -> None:
        assert analysis.decisions.by_parse_path == {
            "structured": 4,
            FORCED_PARSE_PATH: 2,
            "heuristic": 1,
            "rate_limited_rest": 1,
        }

    def test_forced_action_rate_is_the_headline_kpi(self, analysis: RunAnalysis) -> None:
        assert analysis.decisions.total == 8
        assert analysis.decisions.forced_actions == 2
        assert analysis.decisions.forced_action_rate == pytest.approx(0.25)

    def test_structured_and_mechanism_split(self, analysis: RunAnalysis) -> None:
        assert analysis.decisions.structured_decisions == 4
        assert analysis.decisions.structured_rate == pytest.approx(0.5)
        # forced ×2 + heuristic + rate_limited_rest
        assert analysis.decisions.mechanism_decisions == 4

    def test_ticks_without_a_decision_are_counted_separately(
        self, analysis: RunAnalysis,
    ) -> None:
        assert analysis.meta.ticks == 9
        assert analysis.decisions.ticks_without_decision == 1

    def test_action_and_trigger_breakdowns(self, analysis: RunAnalysis) -> None:
        assert analysis.decisions.by_action_type["tool_use"] == 5
        assert analysis.decisions.by_action_type["rest"] == 2
        assert analysis.decisions.by_action_type["message"] == 1
        assert analysis.decisions.by_trigger["idle"] == 2
        assert analysis.decisions.by_trigger["message"] == 1

    def test_rate_is_none_without_decisions(self) -> None:
        result = analyze_events([plain_event("background.cycle", 0, {"reason": "c"})])
        assert result.decisions.forced_action_rate is None


class TestGoalStats:
    """Goal-tagged vs untagged decisions, and the goal layer's own events."""

    def test_tagged_vs_untagged(self, analysis: RunAnalysis) -> None:
        # The one untagged decision is the heuristic tick that ran with no
        # goal selected; a rate-limited REST keeps the goal it substituted for.
        assert analysis.goals.decisions_with_goal == 7
        assert analysis.goals.decisions_without_goal == 1
        assert analysis.goals.goal_tagged_rate == pytest.approx(0.875)

    def test_distinct_goals_and_lifecycle(self, analysis: RunAnalysis) -> None:
        assert analysis.goals.distinct_goals_decided_for == 2
        assert analysis.goals.spawned == 2
        assert analysis.goals.selected == 1
        assert analysis.goals.progress_events == 1
        assert analysis.goals.status_changes == {"active->paused": 1}

    def test_suppressed_spawns_are_counted_separately(
        self, analysis: RunAnalysis,
    ) -> None:
        """A refused duplicate is not a spawn, and not invisible either."""
        assert analysis.goals.spawns_suppressed == 1
        assert analysis.goals.spawned == 2  # the suppression did not inflate it
        assert "duplicate_of_live_goal" not in analysis.goals.spawn_origins

    def test_spawn_origins_are_provenance(self, analysis: RunAnalysis) -> None:
        assert analysis.goals.spawn_origins == {
            "llm_structured": 1, "heuristic_fallback": 1,
        }


class TestDriveTrajectories:
    """Drive courses, in wall-clock seconds — never in ticks."""

    def test_per_drive_summary(self, analysis: RunAnalysis) -> None:
        curiosity = next(d for d in analysis.drives if d.name == "curiosity")
        assert curiosity.samples == 9
        assert curiosity.first == pytest.approx(0.72)
        assert curiosity.last == pytest.approx(0.45)
        assert curiosity.minimum == pytest.approx(0.20)
        assert curiosity.maximum == pytest.approx(0.72)
        assert curiosity.threshold_crossings == 1

    def test_series_is_in_seconds_since_run_start(self, analysis: RunAnalysis) -> None:
        novelty = next(d for d in analysis.drives if d.name == "novelty")
        offsets = [t for t, _ in novelty.series]
        assert offsets[0] == pytest.approx(10.0)
        assert offsets[-1] == pytest.approx(250.0)
        assert offsets == sorted(offsets)

    def test_seconds_above_threshold_uses_wall_clock(self, analysis: RunAnalysis) -> None:
        """The first tick is at 0.72 (over 0.7) and holds for 30s."""
        curiosity = next(d for d in analysis.drives if d.name == "curiosity")
        assert curiosity.threshold == pytest.approx(0.7)
        assert curiosity.seconds_above_threshold == pytest.approx(30.0)

    def test_series_is_downsampled(self) -> None:
        events = [tick_event(i, i * 10.0) for i in range(1, 200)]
        result = analyze_events(events, series_points=25)
        curiosity = next(d for d in result.drives if d.name == "curiosity")
        assert curiosity.samples == 199
        assert len(curiosity.series) == 25
        # Offsets are relative to the first event, which is itself at t+10.
        assert curiosity.series[0][0] == pytest.approx(0.0)
        assert curiosity.series[-1][0] == pytest.approx(1980.0)


class TestMoodStats:
    """Continuous valence/arousal — labels reported, never used as the measure."""

    def test_valence_statistics_are_continuous(self, analysis: RunAnalysis) -> None:
        valence = analysis.mood.valence
        assert valence["count"] == 9
        assert valence["min"] == pytest.approx(-0.20)
        assert valence["max"] == pytest.approx(0.40)
        assert valence["mean"] == pytest.approx(0.1056, abs=1e-3)
        assert valence["stdev"] > 0

    def test_arousal_and_dominance_are_present(self, analysis: RunAnalysis) -> None:
        assert analysis.mood.arousal["mean"] == pytest.approx(0.4)
        assert analysis.mood.dominance["mean"] == pytest.approx(0.5)

    def test_discrete_emotions_are_averaged(self, analysis: RunAnalysis) -> None:
        assert analysis.mood.discrete_means["joy"] == pytest.approx(0.3)
        assert analysis.mood.discrete_means["curiosity_affect"] == pytest.approx(0.6)

    def test_labels_are_reported_alongside_not_instead(
        self, analysis: RunAnalysis,
    ) -> None:
        assert analysis.mood.label_counts["contemplative"] == 6
        assert analysis.mood.label_counts["pensive"] == 1
        assert analysis.mood.label_counts["excited"] == 1
        report = format_report(analysis)
        assert "labels are threshold cuts" in report


class TestToolStats:
    """Tool frequency and failure rates."""

    def test_frequency_by_tool(self, analysis: RunAnalysis) -> None:
        assert analysis.tools.total_uses == 5
        assert analysis.tools.by_tool == {
            "web_search": 2, "web_fetch": 1, "shell": 1, "journal": 1,
        }

    def test_failure_rate(self, analysis: RunAnalysis) -> None:
        assert analysis.tools.failures == 2
        assert analysis.tools.successes == 3
        assert analysis.tools.failure_rate == pytest.approx(0.4)
        assert analysis.tools.failure_rate_by_tool["web_fetch"] == pytest.approx(1.0)
        assert analysis.tools.failure_rate_by_tool["shell"] == pytest.approx(0.0)

    def test_uses_per_hour_is_wall_clock(self, analysis: RunAnalysis) -> None:
        # 5 uses across a 260-second run.
        assert analysis.tools.uses_per_hour == pytest.approx(5 / (260 / 3600), rel=1e-3)

    def test_egress_audit_summary(self, analysis: RunAnalysis) -> None:
        assert analysis.tools.net_requests == 2
        assert analysis.tools.net_requests_by_host["example.com"] == 1
        assert analysis.tools.net_requests_by_tool["web_search"] == 1

    def test_old_logs_fall_back_to_the_error_prefix(self) -> None:
        """Runs recorded before `tool_success` existed stay analyzable."""
        events = [
            tick_event(1, 0, tool_success=None, result="Found 3 articles"),
            tick_event(2, 30, tool_success=None, result="Error: connection refused"),
        ]
        for event in events:
            event["data"].pop("tool_success")
        result = analyze_events(events)
        assert result.tools.successes == 1
        assert result.tools.failures == 1
        assert result.tools.unknown_outcome == 0

    def test_ungraded_uses_are_flagged_not_guessed(self) -> None:
        event = tick_event(1, 0, tool_success=None, result=None)
        event["data"].pop("tool_success")
        result = analyze_events([event])
        assert result.tools.unknown_outcome == 1
        assert result.tools.failure_rate is None
        assert any("no recorded outcome" in w for w in result.warnings)


class TestBackgroundStats:
    """The background mind's output counts."""

    def test_counts_by_kind(self, analysis: RunAnalysis) -> None:
        background = analysis.background
        assert background.cycles == 1
        assert background.dreams == 1
        assert background.consolidations == 1
        assert background.summaries == 1
        assert background.identity_reflections == 1
        assert background.phase_failures == {"consolidate": 1}

    def test_knowledge_and_compression_totals(self, analysis: RunAnalysis) -> None:
        assert analysis.background.concepts_added == 4
        assert analysis.background.relations_added == 2
        assert analysis.background.episodes_compressed == 12

    def test_identity_mutations_are_counted_by_kind(self, analysis: RunAnalysis) -> None:
        assert analysis.background.identity_mutations == 2
        assert analysis.background.identity_mutations_by_kind == {
            "interest_added": 1, "trait_drifted": 1,
        }

    def test_trait_drift_is_summed_from_before_after(self, analysis: RunAnalysis) -> None:
        assert analysis.background.trait_drift_total["openness"] == pytest.approx(0.02)

    def test_provenance_ratios(self, analysis: RunAnalysis) -> None:
        assert analysis.background.dream_origins == {"llm_composed": 1}
        assert analysis.background.consolidation_origins == {"llm_extracted": 1}


class TestContinuityAndSafety:
    """Phase 1's restore_path provenance and Phase 5's rails."""

    def test_continuity_counts(self, analysis: RunAnalysis) -> None:
        assert analysis.continuity.boots == 1
        assert analysis.continuity.resumed_boots == 0
        assert analysis.continuity.fresh_starts_by_reason == {"no_snapshot": 1}
        assert analysis.continuity.snapshots == 2
        assert analysis.continuity.snapshots_by_reason == {"interval": 1, "shutdown": 1}

    def test_resumed_boot_is_distinguishable_from_cold_start(self) -> None:
        result = analyze_events([
            plain_event("self_state.restored", 0, {"reason": "snapshot"}),
        ])
        assert result.continuity.boots == 1
        assert result.continuity.resumed_boots == 1

    def test_safety_and_endpoint_counts(self, analysis: RunAnalysis) -> None:
        assert analysis.safety.rate_limit_events == 1
        assert analysis.safety.suppressed_tools == {"web_search": 1}
        assert analysis.safety.llm_health_ok == 1
        assert analysis.safety.llm_health_failed == 0

    def test_failed_health_check_is_recorded(self) -> None:
        result = analyze_events([
            plain_event("llm.health", 0, {"ok": False}, outcome="failed"),
        ])
        assert result.safety.llm_health_failed == 1


class TestMeta:
    """Run framing: duration, cadence, event mix."""

    def test_duration_and_cadence(self, analysis: RunAnalysis) -> None:
        assert analysis.meta.duration_seconds == pytest.approx(260.0)
        assert analysis.meta.ticks == 9
        assert analysis.meta.first_tick == 1
        assert analysis.meta.last_tick == 9
        assert analysis.meta.seconds_per_tick == pytest.approx(32.5)

    def test_event_type_census(self, analysis: RunAnalysis) -> None:
        assert analysis.meta.event_types["consciousness.tick"] == 9
        assert analysis.meta.event_types["goal.spawned"] == 2
        assert analysis.meta.entity_ids == ["default"]

    def test_since_filters_to_a_window(
        self, synthetic_events: list[dict[str, Any]],
    ) -> None:
        """The watchdog's rolling window: only the tail is analyzed."""
        result = analyze_events(synthetic_events, since=BASE_TIME + 200)
        assert result.meta.ticks == 2
        assert result.decisions.by_parse_path == {
            "rate_limited_rest": 1, "structured": 1,
        }


# ── Report rendering ─────────────────────────────────────────────────────────


class TestReport:
    """The text report is what an operator actually reads."""

    def test_report_carries_every_required_section(self, analysis: RunAnalysis) -> None:
        report = format_report(analysis)
        for section in (
            "DECISIONS", "GOALS", "DRIVES", "MOOD", "TOOLS",
            "BACKGROUND MIND", "CONTINUITY", "SAFETY",
        ):
            assert section in report
        assert "FORCED-ACTION RATE" in report
        assert "25.00%" in report

    def test_report_shows_drive_sparklines(self, analysis: RunAnalysis) -> None:
        report = format_report(analysis)
        assert any(char in report for char in "▁▂▃▄▅▆▇█")

    def test_sparkline_scales_between_bounds(self) -> None:
        assert sparkline([0.0, 1.0]) == "▁█"
        assert sparkline([]) == ""

    def test_report_surfaces_warnings(self, tmp_path: Path) -> None:
        path = tmp_path / "warn.jsonl"
        path.write_text("garbage\n")
        report = format_report(analyze_file(path))
        assert "WARNINGS" in report


# ── CLI ──────────────────────────────────────────────────────────────────────


class TestCLI:
    """`prometheus analyze` — the thin wrapper over the module."""

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "prometheus.main", "analyze", *args],
            capture_output=True, text=True, timeout=120,
        )

    def test_text_report(self, synthetic_log: Path) -> None:
        result = self.run(str(synthetic_log))
        assert result.returncode == 0
        assert "PROMETHEUS RUN ANALYSIS" in result.stdout
        assert "FORCED-ACTION RATE" in result.stdout

    def test_json_output_is_machine_readable(self, synthetic_log: Path) -> None:
        result = self.run(str(synthetic_log), "--json")
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["decisions"]["forced_action_rate"] == 0.25
        assert payload["tools"]["failure_rate"] == 0.4
        assert payload["background"]["dreams"] == 1

    def test_missing_log_exits_nonzero(self, tmp_path: Path) -> None:
        result = self.run(str(tmp_path / "nope.jsonl"))
        assert result.returncode == 1
        assert "no such event log" in result.stderr

    def test_bad_since_is_rejected(self, synthetic_log: Path) -> None:
        result = self.run(str(synthetic_log), "--since", "yesterday")
        assert result.returncode == 1
        assert "--since" in result.stderr

    def test_since_accepts_a_duration(self, synthetic_log: Path) -> None:
        result = self.run(str(synthetic_log), "--since", "1s", "--json")
        assert result.returncode == 0
        # The synthetic log is years old, so a 1-second window sees nothing.
        assert json.loads(result.stdout)["meta"]["events_total"] == 0


# ── Against a real log ───────────────────────────────────────────────────────


class RecordedLLM(LLMProvider):
    """Mock provider that always picks the test tool."""

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="I'll look this up.", model="mock", usage={})

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "action_type": "tool_use",
            "tool_name": "flaky_tool",
            "tool_args": {},
            "reasoning": "curiosity",
        }

    async def close(self) -> None:
        pass


class FlakyTool(BaseTool):
    """Succeeds, then fails, alternating — so the log has both outcomes."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "flaky_tool"

    @property
    def description(self) -> str:
        return "Sometimes works"

    @property
    def drives(self) -> list[str]:
        return ["curiosity"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls += 1
        if self.calls % 2:
            return ToolResult(success=True, output="worked")
        return ToolResult(success=False, error="did not work")


class TestAgainstARealLog:
    """The analysis must keep matching what the logger actually writes."""

    @pytest.mark.asyncio
    async def test_live_loop_log_analyzes(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.goals.db_path = str(tmp_path / "goals.db")
        config.background.enabled = False
        log_path = tmp_path / "events.jsonl"

        registry = ToolRegistry()
        registry.register(FlakyTool())
        loop = ConsciousnessLoop(
            config=config,
            llm=RecordedLLM(),
            event_bus=EventBus(namespace="analysis-test"),
            event_logger=EventLogger(log_path=str(log_path)),
            episodic_memory=EpisodicMemory(
                db_path=str(tmp_path / "chroma"), collection_name="analysis",
            ),
            semantic_memory=SemanticMemory(db_path=str(tmp_path / "semantic.db")),
            tool_registry=registry,
        )
        for drive in loop._drives.drives.values():
            drive.set_value(0.9)

        for _ in range(4):
            await loop.tick()
        await loop.snapshot_self_state(reason="manual")

        result = analyze_file(log_path)

        assert result.meta.ticks == 4
        assert result.decisions.total == 4
        assert result.decisions.forced_action_rate is not None
        assert result.tools.total_uses >= 1
        assert result.tools.successes + result.tools.failures == result.tools.total_uses
        assert result.tools.unknown_outcome == 0
        assert result.continuity.snapshots == 1
        assert {d.name for d in result.drives} >= {"curiosity", "novelty", "rest"}
        assert result.mood.samples == 4
        assert result.mood.valence["count"] == 4
        # Every decision this run made carried a goal id.
        assert result.goals.decisions_with_goal + result.goals.decisions_without_goal == 4
        assert not [w for w in result.warnings if "unparseable" in w]

    @pytest.mark.asyncio
    async def test_failure_rate_matches_the_tool(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.persistence.path = str(tmp_path / "self_state.json")
        config.goals.db_path = str(tmp_path / "goals2.db")
        config.background.enabled = False
        config.safety.max_actions_per_hour = 1000
        log_path = tmp_path / "events2.jsonl"

        tool = FlakyTool()
        registry = ToolRegistry()
        registry.register(tool)
        loop = ConsciousnessLoop(
            config=config,
            llm=RecordedLLM(),
            event_bus=EventBus(namespace="analysis-test-2"),
            event_logger=EventLogger(log_path=str(log_path)),
            episodic_memory=EpisodicMemory(
                db_path=str(tmp_path / "chroma2"), collection_name="analysis2",
            ),
            semantic_memory=SemanticMemory(db_path=str(tmp_path / "semantic2.db")),
            tool_registry=registry,
        )
        for drive in loop._drives.drives.values():
            drive.set_value(0.9)

        for _ in range(6):
            await loop.tick()

        result = analyze_file(log_path)
        assert result.tools.total_uses == tool.calls
        assert result.tools.failures == tool.calls // 2
