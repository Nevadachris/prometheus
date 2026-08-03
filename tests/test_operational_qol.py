"""Tests for Build Plan 2 Phase F — operational quality of life.

Three mechanisms, and the property each one exists to hold:

- **One log per boot.** A night of restarts must leave one file per run, not
  one file that silently contains eight of them (which is what the operator's
  archived `run-003` turned out to be).
- **`prometheus analyze` merges them.** Several paths, a glob or a directory
  become one chronological report — and a pre-rotation single log still reads
  exactly as it always did (Hard Constraint 5).
- **onnxruntime is told its thread count.** Explicitly, where ChromaDB builds
  its embedding session, so ORT writes no affinity plan and no per-thread
  stderr warnings inside a container. The seam is somebody else's module, so a
  test drives the real ChromaDB class and fails if upstream moves it.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from prometheus.analysis import (
    analyze_file,
    analyze_files,
    format_report,
    resolve_log_paths,
)
from prometheus.config import PrometheusConfig
from prometheus.events.logger import BOOT_STAMP_FORMAT, EventLogger, boot_log_path, boot_stamp
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.main import DEFAULT_LOG_PATTERN
from prometheus.memory.onnx_threads import (
    ALREADY_CONFIGURED,
    CONFIGURED,
    DISABLED,
    NOT_CONFIGURED,
    RESTORED,
    configure_onnx_threads,
    restore_onnx_threads,
)

BASE_TIME = 1_770_000_000.0


def iso(offset: float) -> str:
    """ISO-8601 timestamp `offset` seconds into the synthetic night."""
    return datetime.fromtimestamp(BASE_TIME + offset, tz=timezone.utc).isoformat()


def tick(number: int, offset: float, *, parse_path: str = "structured") -> dict[str, Any]:
    """A minimal `consciousness.tick` event with a known timestamp."""
    return {
        "timestamp": iso(offset),
        "event_type": "consciousness.tick",
        "entity_id": "default",
        "data": {
            "tick_number": number,
            "action": "wait",
            "parse_path": parse_path,
            "drives": {"curiosity": 0.5},
            "goal_id": "goal-1",
        },
        "state_after": {
            "timestamp": BASE_TIME + offset,
            "emotions": {"valence": 0.1, "arousal": 0.4, "dominance": 0.5},
            "mood": "content",
        },
    }


def opened(offset: float, path: str, *, rotated: bool = True) -> dict[str, Any]:
    """The `log.opened` line a boot writes at the head of its file."""
    return {
        "timestamp": iso(offset),
        "event_type": "log.opened",
        "entity_id": "default",
        "data": {
            "reason": "per_boot_rotation" if rotated else "single_file",
            "path": path,
            "base_path": "logs/events.jsonl",
            "rotate_per_boot": rotated,
            "pid": 1234,
        },
        "trigger": "boot",
    }


def write_log(path: Path, events: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8",
    )
    return path


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ── Naming ───────────────────────────────────────────────────────────────────


class TestBootLogNaming:
    """`logs/events.jsonl` + a boot time → this boot's own file."""

    def test_derives_a_stamped_name_beside_the_configured_path(
        self, tmp_path: Path,
    ) -> None:
        path = boot_log_path(tmp_path / "events.jsonl", BASE_TIME)
        assert path.parent == tmp_path
        assert path.name == f"events-{boot_stamp(BASE_TIME)}.jsonl"
        assert path.suffix == ".jsonl"

    def test_stamp_is_utc_and_fixed_width(self) -> None:
        stamp = boot_stamp(BASE_TIME)
        assert stamp.endswith("Z")
        assert len(stamp) == len("20260803T053300Z")
        assert datetime.strptime(stamp, BOOT_STAMP_FORMAT).replace(
            tzinfo=timezone.utc,
        ).timestamp() == pytest.approx(BASE_TIME, abs=1.0)

    def test_lexical_order_is_chronological_order(self, tmp_path: Path) -> None:
        """`ls` and a glob both have to hand the boots over in order."""
        names = [
            boot_log_path(tmp_path / "events.jsonl", BASE_TIME + offset).name
            for offset in (0, 3600, 86400, 86400 * 200)
        ]
        assert names == sorted(names)

    def test_a_second_boot_in_the_same_second_gets_its_own_file(
        self, tmp_path: Path,
    ) -> None:
        """Two boots sharing a file is the conflation rotation exists to end."""
        first = boot_log_path(tmp_path / "events.jsonl", BASE_TIME)
        first.touch()
        second = boot_log_path(tmp_path / "events.jsonl", BASE_TIME)
        assert second != first
        assert second.name.endswith("-2.jsonl")

    def test_a_path_without_a_suffix_still_works(self, tmp_path: Path) -> None:
        path = boot_log_path(tmp_path / "events", BASE_TIME)
        assert path.name == f"events-{boot_stamp(BASE_TIME)}"

    def test_now_is_used_when_no_boot_time_is_given(self, tmp_path: Path) -> None:
        path = boot_log_path(tmp_path / "events.jsonl")
        assert path.name.startswith("events-")
        assert path.name.endswith(".jsonl")


# ── The logger ───────────────────────────────────────────────────────────────


class TestEventLoggerRotation:
    """What the logger does with the flag, and what it does without it."""

    @pytest.mark.asyncio
    async def test_rotation_off_writes_exactly_where_it_was_told(
        self, tmp_path: Path,
    ) -> None:
        """The default. Every caller that names a path still gets that path."""
        path = tmp_path / "events.jsonl"
        logger = EventLogger(log_path=str(path))
        assert logger.rotate_per_boot is False
        assert logger.path == path
        await logger.log(event_type="test", data={})
        await logger.close()
        assert len(read_events(path)) == 1
        assert list(tmp_path.glob("events-*.jsonl")) == []

    @pytest.mark.asyncio
    async def test_rotation_on_writes_a_stamped_file(self, tmp_path: Path) -> None:
        logger = EventLogger(
            log_path=str(tmp_path / "events.jsonl"),
            rotate_per_boot=True,
            boot_time=BASE_TIME,
        )
        assert logger.path.name == f"events-{boot_stamp(BASE_TIME)}.jsonl"
        assert logger.base_path == tmp_path / "events.jsonl"
        await logger.log(event_type="test", data={})
        await logger.close()
        assert len(read_events(logger.path)) == 1
        assert not (tmp_path / "events.jsonl").exists()

    def test_the_file_exists_from_construction(self, tmp_path: Path) -> None:
        """The watchdog's heartbeat stats the newest log; it must be there."""
        logger = EventLogger(
            log_path=str(tmp_path / "events.jsonl"), rotate_per_boot=True,
        )
        assert logger.path.exists()

    def test_parent_directories_are_created_when_rotating(self, tmp_path: Path) -> None:
        logger = EventLogger(
            log_path=str(tmp_path / "nested" / "deep" / "events.jsonl"),
            rotate_per_boot=True,
        )
        assert logger.path.parent.is_dir()

    @pytest.mark.asyncio
    async def test_log_opened_records_the_files_own_provenance(
        self, tmp_path: Path,
    ) -> None:
        logger = EventLogger(
            log_path=str(tmp_path / "events.jsonl"),
            rotate_per_boot=True,
            boot_time=BASE_TIME,
        )
        await logger.log_opened()
        await logger.close()

        events = read_events(logger.path)
        assert len(events) == 1
        assert events[0]["event_type"] == "log.opened"
        assert events[0]["data"]["reason"] == "per_boot_rotation"
        assert events[0]["data"]["path"] == str(logger.path)
        assert events[0]["data"]["base_path"] == str(tmp_path / "events.jsonl")
        assert events[0]["data"]["rotate_per_boot"] is True
        assert events[0]["trigger"] == "boot"

    @pytest.mark.asyncio
    async def test_log_opened_says_so_when_the_log_is_shared(
        self, tmp_path: Path,
    ) -> None:
        """Un-rotated, the event is how many boots are inside one file."""
        path = tmp_path / "events.jsonl"
        for _ in range(3):
            logger = EventLogger(log_path=str(path))
            await logger.log_opened()
            await logger.close()

        events = read_events(path)
        assert [e["data"]["reason"] for e in events] == ["single_file"] * 3
        assert analyze_file(path).continuity.log_opens == 3


# ── Two boots, two files, one report ─────────────────────────────────────────


class BootingLLM(LLMProvider):
    """A mind that thinks and then waits — enough to make a boot log ticks."""

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="A quiet thought.", model="mock", usage={})

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        if "title" in schema.get("properties", {}):
            return {
                "title": "Understand the log rotation",
                "description": "Read what each boot writes.",
                "motivation": {"curiosity": 0.8},
                "open_questions": ["Where does each boot write?"],
                "next_actions": [{"description": "Look", "tool": "journal"}],
            }
        return {
            "action_type": "wait",
            "tool_name": None,
            "tool_args": {},
            "reasoning": "settling in",
        }

    async def close(self) -> None:
        pass


class TestTwoBootsProduceTwoLogs:
    """The phase's done-when, end to end through the real boot path."""

    async def boot(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Start the whole app once, tick, shut down; return its log file."""
        from prometheus.api.server import PrometheusApp

        config = PrometheusConfig()
        config.background.enabled = False
        config.consciousness.min_tick_rate = 0.05
        config.consciousness.max_tick_rate = 0.05
        config.drives.curiosity.initial_value = 0.95
        app = PrometheusApp(config)
        monkeypatch.setattr(
            "prometheus.api.server.create_provider", lambda cfg: BootingLLM(),
        )

        await app._startup()
        try:
            for _ in range(100):
                await asyncio.sleep(0.05)
                if app.consciousness and app.consciousness._tick_number >= 2:
                    break
            path = app.event_logger.path
        finally:
            await app._shutdown()
        return path

    @pytest.mark.asyncio
    async def test_two_boots_two_files_and_analyze_merges_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        first = await self.boot(tmp_path, monkeypatch)
        second = await self.boot(tmp_path, monkeypatch)

        # Two boots, two files — neither of them the configured path.
        assert first != second
        logs = sorted((tmp_path / "logs").glob("events*.jsonl"))
        assert [p.name for p in logs] == sorted({first.name, second.name})
        assert len(logs) == 2
        assert not (tmp_path / "logs" / "events.jsonl").exists()

        # Each one says which boot wrote it, in its own first line.
        for log in logs:
            events = read_events(log)
            assert events[0]["event_type"] == "log.opened"
            assert Path(events[0]["data"]["path"]).name == log.name
            assert any(e["event_type"] == "consciousness.tick" for e in events)

        # And analyze merges the night back into one report.
        merged = analyze_files(logs)
        separate = [analyze_file(log) for log in logs]
        assert merged.meta.ticks == sum(part.meta.ticks for part in separate)
        assert merged.meta.events_total == sum(
            part.meta.events_total for part in separate
        )
        assert [Path(s.path) for s in merged.meta.segments] == logs
        assert merged.continuity.log_opens == 2
        assert "LOGS MERGED" in format_report(merged)

    @pytest.mark.asyncio
    async def test_rotation_can_be_turned_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An operator who wants the old single file keeps it."""
        from prometheus.api.server import PrometheusApp

        monkeypatch.chdir(tmp_path)
        config = PrometheusConfig()
        config.logging.rotate_per_boot = False
        config.background.enabled = False
        app = PrometheusApp(config)
        monkeypatch.setattr(
            "prometheus.api.server.create_provider", lambda cfg: BootingLLM(),
        )
        await app._startup()
        try:
            assert app.event_logger.path == Path("logs/events.jsonl")
        finally:
            await app._shutdown()
        assert (tmp_path / "logs" / "events.jsonl").exists()


# ── Merging ──────────────────────────────────────────────────────────────────


@pytest.fixture
def night(tmp_path: Path) -> list[Path]:
    """Three boots of a synthetic night, one file each, with a gap between."""
    logs = tmp_path / "logs"
    logs.mkdir()
    first = write_log(
        logs / "events-20260803T000000Z.jsonl",
        [opened(1, "events-20260803T000000Z.jsonl"), tick(1, 1), tick(2, 11)],
    )
    second = write_log(
        logs / "events-20260803T010000Z.jsonl",
        [opened(3601, "events-20260803T010000Z.jsonl"), tick(3, 3601), tick(4, 3611)],
    )
    third = write_log(
        logs / "events-20260803T020000Z.jsonl",
        [opened(7201, "events-20260803T020000Z.jsonl"), tick(5, 7201), tick(6, 7211)],
    )
    return [first, second, third]


class TestAnalyzeMerges:
    """Several files, one run report."""

    def test_events_merge_chronologically_whatever_the_argument_order(
        self, night: list[Path],
    ) -> None:
        shuffled = [night[2], night[0], night[1]]
        result = analyze_files(shuffled)
        assert result.meta.ticks == 6
        assert result.meta.first_tick == 1
        assert result.meta.last_tick == 6
        # The drive series is only meaningful if the merge really is ordered.
        series = result.drives[0].series
        assert [round(t) for t, _ in series] == sorted(round(t) for t, _ in series)
        assert result.meta.duration_seconds == pytest.approx(7210.0)

    def test_interleaved_files_are_woven_not_concatenated(
        self, tmp_path: Path,
    ) -> None:
        """Two logs whose timestamps overlap must interleave by time."""
        a = write_log(tmp_path / "a.jsonl", [tick(1, 0), tick(3, 20)])
        b = write_log(tmp_path / "b.jsonl", [tick(2, 10), tick(4, 30)])
        result = analyze_files([a, b])
        times = [t for t, _ in result.drives[0].series]
        assert times == sorted(times)
        assert result.meta.ticks == 4

    def test_each_file_is_a_segment(self, night: list[Path]) -> None:
        result = analyze_files(night)
        assert len(result.meta.segments) == 3
        assert [s.ticks for s in result.meta.segments] == [2, 2, 2]
        assert [s.events for s in result.meta.segments] == [3, 3, 3]
        assert [s.first_tick for s in result.meta.segments] == [1, 3, 5]
        assert all(s.duration_seconds == pytest.approx(10.0) for s in result.meta.segments)
        assert result.meta.sources == [str(p) for p in night]
        assert "3 logs" in result.meta.source

    def test_cadence_is_pooled_inside_boots_not_across_the_gaps(
        self, night: list[Path],
    ) -> None:
        """Downtime between boots is not time the entity spent ticking."""
        result = analyze_files(night)
        # Three boots of two ticks 10s apart: 30s of ticking over 3 intervals.
        assert result.meta.seconds_per_tick == pytest.approx(10.0)
        assert result.meta.covered_seconds == pytest.approx(30.0)
        # The naive reading — the whole span over all ticks — is two hours out.
        assert result.meta.duration_seconds > 7000

    def test_log_opens_counts_the_boots(self, night: list[Path]) -> None:
        assert analyze_files(night).continuity.log_opens == 3

    def test_since_still_windows_a_merge(self, night: list[Path]) -> None:
        result = analyze_files(night, since=BASE_TIME + 7000)
        assert result.meta.ticks == 2
        assert result.continuity.log_opens == 1
        assert [s.events for s in result.meta.segments] == [0, 0, 3]

    def test_unparseable_lines_are_attributed_to_their_file(
        self, tmp_path: Path,
    ) -> None:
        a = tmp_path / "a.jsonl"
        a.write_text(json.dumps(tick(1, 0)) + "\nnot json\n")
        b = write_log(tmp_path / "b.jsonl", [tick(2, 10)])

        result = analyze_files([a, b])
        assert result.meta.events_unparseable == 1
        assert any("a.jsonl: line 2" in w for w in result.warnings)
        assert result.meta.segments[0].unparseable_lines == 1
        assert result.meta.segments[1].unparseable_lines == 0

    def test_concurrent_logs_are_flagged(self, tmp_path: Path) -> None:
        """Two processes writing at once is a real, silent operator problem."""
        a = write_log(tmp_path / "a.jsonl", [tick(1, 0), tick(2, 100)])
        b = write_log(tmp_path / "b.jsonl", [tick(3, 50), tick(4, 150)])
        result = analyze_files([a, b])
        assert any("overlap in time" in w for w in result.warnings)

    def test_sequential_logs_are_not_flagged(self, night: list[Path]) -> None:
        assert not [w for w in analyze_files(night).warnings if "overlap" in w]

    def test_a_file_without_timestamps_sorts_last_and_says_so(
        self, tmp_path: Path,
    ) -> None:
        timed = write_log(tmp_path / "timed.jsonl", [tick(1, 0), tick(2, 10)])
        untimed = tmp_path / "untimed.jsonl"
        event = tick(3, 20)
        event["timestamp"] = "not a time"
        write_log(untimed, [event])

        result = analyze_files([untimed, timed])
        assert result.meta.ticks == 3
        assert any("no event carried a parseable timestamp" in w for w in result.warnings)

    def test_an_event_with_a_bad_timestamp_keeps_its_place(
        self, tmp_path: Path,
    ) -> None:
        """It inherits its neighbours' time rather than migrating to an end."""
        events = [tick(1, 0), tick(2, 10), tick(3, 20)]
        events[1]["timestamp"] = ""
        a = write_log(tmp_path / "a.jsonl", events)
        b = write_log(tmp_path / "b.jsonl", [tick(4, 30)])
        result = analyze_files([a, b])
        assert result.meta.ticks == 4
        assert result.meta.last_tick == 4

    def test_the_report_names_every_log_it_merged(self, night: list[Path]) -> None:
        report = format_report(analyze_files(night))
        assert "LOGS MERGED" in report
        for path in night:
            assert path.name in report
        assert "process(es) wrote these logs" in report


class TestOldLogsStayAnalyzable:
    """Hard Constraint 5: nothing here may cost a pre-rotation run its report."""

    @pytest.fixture
    def legacy(self, tmp_path: Path) -> Path:
        """One file, several boots inside it, no `log.opened` events at all."""
        return write_log(
            tmp_path / "events.jsonl",
            [tick(n, n * 18.09) for n in range(1, 21)],
        )

    def test_single_file_analysis_is_unchanged(self, legacy: Path) -> None:
        result = analyze_file(legacy)
        assert result.meta.source == str(legacy)
        assert result.meta.sources == [str(legacy)]
        assert result.meta.ticks == 20
        assert result.meta.seconds_per_tick == pytest.approx(18.09, abs=0.01)
        assert result.decisions.total == 20

    def test_one_file_is_one_segment(self, legacy: Path) -> None:
        result = analyze_file(legacy)
        assert len(result.meta.segments) == 1
        assert result.meta.segments[0].ticks == 20
        assert result.meta.covered_seconds == result.meta.duration_seconds

    def test_missing_log_opened_reports_zero_not_a_guess(self, legacy: Path) -> None:
        assert analyze_file(legacy).continuity.log_opens == 0

    def test_the_report_has_no_merge_section_for_one_file(self, legacy: Path) -> None:
        assert "LOGS MERGED" not in format_report(analyze_file(legacy))

    def test_analyze_file_and_analyze_files_agree(self, legacy: Path) -> None:
        assert analyze_file(legacy).model_dump() == analyze_files([legacy]).model_dump()


# ── Which files ──────────────────────────────────────────────────────────────


class TestLogPathResolution:
    """Paths, globs and directories — whatever the operator actually types."""

    @pytest.fixture
    def logs(self, tmp_path: Path) -> Path:
        directory = tmp_path / "logs"
        directory.mkdir()
        for name in (
            "events-20260803T000000Z.jsonl",
            "events-20260803T010000Z.jsonl",
            "events.jsonl",
            "notes.txt",
        ):
            (directory / name).write_text("")
        return directory

    def test_explicit_paths_are_kept_in_order(self, logs: Path) -> None:
        given = [logs / "events.jsonl", logs / "events-20260803T000000Z.jsonl"]
        assert resolve_log_paths(given) == given

    def test_a_glob_expands_chronologically(self, logs: Path) -> None:
        found = resolve_log_paths([str(logs / "events-*.jsonl")])
        assert [p.name for p in found] == [
            "events-20260803T000000Z.jsonl", "events-20260803T010000Z.jsonl",
        ]

    def test_the_default_pattern_matches_both_eras(self, logs: Path) -> None:
        found = resolve_log_paths([str(logs / "events*.jsonl")])
        assert {p.name for p in found} == {
            "events.jsonl",
            "events-20260803T000000Z.jsonl",
            "events-20260803T010000Z.jsonl",
        }

    def test_a_directory_expands_to_its_jsonl_files(self, logs: Path) -> None:
        found = resolve_log_paths([str(logs)])
        assert {p.name for p in found} == {
            "events.jsonl",
            "events-20260803T000000Z.jsonl",
            "events-20260803T010000Z.jsonl",
        }
        assert all(p.suffix == ".jsonl" for p in found)

    def test_duplicates_are_dropped_keeping_first_mention(self, logs: Path) -> None:
        found = resolve_log_paths(
            [str(logs / "events.jsonl"), str(logs / "events*.jsonl")],
        )
        assert [p.name for p in found][0] == "events.jsonl"
        assert len(found) == len(set(p.resolve() for p in found))

    def test_a_pattern_that_matches_nothing_is_reported_not_raised(
        self, logs: Path,
    ) -> None:
        missing: list[str] = []
        found = resolve_log_paths(
            [str(logs / "events.jsonl"), str(logs / "nope-*.jsonl")], missing=missing,
        )
        assert [p.name for p in found] == ["events.jsonl"]
        assert missing == [str(logs / "nope-*.jsonl")]

    def test_directories_are_never_returned_as_logs(self, tmp_path: Path) -> None:
        (tmp_path / "events-dir.jsonl").mkdir()
        assert resolve_log_paths([str(tmp_path / "events-*.jsonl")]) == []


class TestAnalyzeCLI:
    """`prometheus analyze` over a rotated deployment."""

    def run(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "prometheus.main", "analyze", *args],
            capture_output=True, text=True, timeout=180,
            cwd=str(cwd) if cwd else None,
        )

    def test_several_paths_are_merged(self, night: list[Path]) -> None:
        result = self.run(*[str(p) for p in night], "--json")
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["meta"]["ticks"] == 6
        assert len(payload["meta"]["segments"]) == 3
        assert payload["continuity"]["log_opens"] == 3

    def test_a_quoted_glob_is_expanded_by_the_cli(self, night: list[Path]) -> None:
        """The shell may not have expanded it — `--since '...'` style quoting."""
        pattern = str(night[0].parent / "events-*.jsonl")
        result = self.run(pattern, "--json")
        assert result.returncode == 0
        assert json.loads(result.stdout)["meta"]["ticks"] == 6

    def test_a_directory_works(self, night: list[Path]) -> None:
        result = self.run(str(night[0].parent), "--json")
        assert result.returncode == 0
        assert json.loads(result.stdout)["meta"]["ticks"] == 6

    def test_the_default_finds_a_rotated_deployment(self, night: list[Path]) -> None:
        result = self.run("--json", cwd=night[0].parent.parent)
        assert result.returncode == 0
        assert json.loads(result.stdout)["meta"]["ticks"] == 6

    def test_nothing_at_all_exits_nonzero(self, tmp_path: Path) -> None:
        result = self.run(cwd=tmp_path)
        assert result.returncode == 1
        assert "no such event log" in result.stderr
        assert DEFAULT_LOG_PATTERN in result.stderr

    def test_one_bad_pattern_does_not_cost_the_good_ones(
        self, night: list[Path],
    ) -> None:
        result = self.run(str(night[0]), str(night[0].parent / "typo*.jsonl"), "--json")
        assert result.returncode == 0
        assert "warning: matched no event log" in result.stderr
        assert json.loads(result.stdout)["meta"]["ticks"] == 2

    def test_the_text_report_lists_the_merged_logs(self, night: list[Path]) -> None:
        result = self.run(*[str(p) for p in night])
        assert result.returncode == 0
        assert "LOGS MERGED" in result.stdout
        assert night[1].name in result.stdout


# ── onnxruntime ──────────────────────────────────────────────────────────────


@pytest.fixture
def restore_session_options(monkeypatch: pytest.MonkeyPatch):
    """See onnxruntime as it ships, and leave it however it was found.

    The patch is process-global by nature, and any test in this suite that
    boots the app installs it — so these tests start by putting onnxruntime's
    own class back, and restore whatever was installed when they are done.
    """
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ort, "SessionOptions", ort.SessionOptions)
    restore_onnx_threads()
    return ort


class TestOnnxThreadCount:
    """The thread count has to reach the session ChromaDB actually builds."""

    def test_configuring_presets_the_thread_count(
        self, restore_session_options,
    ) -> None:
        ort = restore_session_options
        assert ort.SessionOptions().intra_op_num_threads == 0  # ORT's default: auto
        assert configure_onnx_threads(1) == CONFIGURED
        assert ort.SessionOptions().intra_op_num_threads == 1

    def test_it_is_a_default_not_an_override(self, restore_session_options) -> None:
        """Anything that wants its own thread count still gets it."""
        ort = restore_session_options
        configure_onnx_threads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        assert options.intra_op_num_threads == 4

    def test_calling_twice_is_a_no_op(self, restore_session_options) -> None:
        assert configure_onnx_threads(2) == CONFIGURED
        assert configure_onnx_threads(2) == ALREADY_CONFIGURED
        assert restore_session_options.SessionOptions().intra_op_num_threads == 2

    def test_zero_leaves_onnxruntime_alone(self, restore_session_options) -> None:
        assert configure_onnx_threads(0) == DISABLED
        assert restore_session_options.SessionOptions().intra_op_num_threads == 0

    def test_the_patch_is_reversible(self, restore_session_options) -> None:
        ort = restore_session_options
        shipped = ort.SessionOptions
        assert restore_onnx_threads() == NOT_CONFIGURED
        configure_onnx_threads(1)
        assert ort.SessionOptions is not shipped
        assert restore_onnx_threads() == RESTORED
        assert ort.SessionOptions is shipped
        assert ort.SessionOptions().intra_op_num_threads == 0

    def test_a_missing_onnxruntime_is_not_an_error(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "onnxruntime":
                raise ImportError("no onnxruntime here")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)
        assert configure_onnx_threads(1) == "onnxruntime_missing"

    def test_chromas_own_embedding_session_gets_the_thread_count(
        self, restore_session_options, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The seam, asserted against the real ChromaDB class.

        ChromaDB builds its `SessionOptions` inside a cached property with no
        hook of its own, so this is the test that fails loudly if a ChromaDB
        upgrade ever moves the seam — the alternative is a fix that silently
        stops working and an operator whose stderr fills up again.
        """
        ort = restore_session_options
        chroma_onnx = pytest.importorskip(
            "chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2",
        )

        configure_onnx_threads(1)

        captured: dict[str, Any] = {}

        def spy(model_path: str, *args: Any, **kwargs: Any) -> Any:
            captured["path"] = model_path
            captured["options"] = kwargs.get("sess_options")
            raise RuntimeError("stop before loading the model")

        monkeypatch.setattr(ort, "InferenceSession", spy)

        embedder = chroma_onnx.ONNXMiniLM_L6_V2()
        with pytest.raises(RuntimeError):
            _ = embedder.model

        assert captured["options"] is not None
        assert captured["options"].intra_op_num_threads == 1
        # ChromaDB's own settings still apply on top of ours.
        assert captured["options"].log_severity_level == 3

    def test_onnx_threads_are_configured_before_memory_is_built(self) -> None:
        """A session built before the call would already have the bad default."""
        source = (
            Path(__file__).resolve().parent.parent
            / "prometheus" / "api" / "server.py"
        ).read_text()
        assert source.index("configure_onnx_threads(") < source.index("EpisodicMemory(")


class TestOnnxConfig:
    """The knob, and what it says."""

    def test_default_is_one_thread(self) -> None:
        assert PrometheusConfig().memory.onnx_intra_op_threads == 1

    def test_documented_in_the_example_config(self) -> None:
        example = (
            Path(__file__).resolve().parent.parent / "config.example.yaml"
        ).read_text()
        assert "onnx_intra_op_threads" in example
        assert "rotate_per_boot" in example


class TestRotationConfig:
    """Rotation is on by default; the knob turns it off."""

    def test_default_is_on(self) -> None:
        assert PrometheusConfig().logging.rotate_per_boot is True

    def test_the_configured_path_is_still_the_base(self) -> None:
        config = PrometheusConfig()
        assert config.logging.event_log_path == "logs/events.jsonl"
        assert boot_log_path(config.logging.event_log_path, BASE_TIME).parent == Path(
            "logs",
        )


# ── Timing sanity ────────────────────────────────────────────────────────────


class TestBootStampIsUsable:
    """Small properties an operator relies on without thinking about them."""

    def test_a_stamp_taken_now_is_now(self) -> None:
        before = time.time()
        stamp = boot_stamp()
        parsed = datetime.strptime(stamp, BOOT_STAMP_FORMAT).replace(
            tzinfo=timezone.utc,
        ).timestamp()
        assert before - 2 <= parsed <= time.time() + 2
