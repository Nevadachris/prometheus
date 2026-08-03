"""Run analysis — turning a JSONL event log into a run's statistics.

Every subsystem in this repo writes structured events (`logs/events*.jsonl`,
one file per boot); this module is the reader that makes them answer questions.
It exists for three consumers:

1. **`prometheus analyze [logs…]`** — the CLI wrapper in
   `prometheus/main.py`, which prints a run report or dumps JSON.
2. **The observation papers** (`docs/observations/`) — every finding in a
   writeup has to be reproducible from the log it was measured on, and the
   epistemic taxonomy those papers are audited against turns on numbers this
   module computes: the `parse_path` mix (was the causal pathway the LLM's
   choice or a hardcoded one?), wall-clock timing (not tick counts), and
   continuous valence/arousal (not threshold-cut mood labels).
3. **The host-side watchdog** (`docs/OPERATIONS.md`) — same computations, so
   the brake fires on the same definition of "anomalous" that the reports use,
   rather than a second implementation that can disagree with the first.

Design rules, in the same spirit as the rest of the codebase:

- **Never raise on a bad log.** A truncated final line, an unparseable record,
  a field a future phase renames — all are counted and reported, never fatal.
  A log that cannot be read at all still yields a report saying so.
- **Say what is missing.** Statistics computed from zero samples are reported
  as absent, not as zero: `forced_action_rate` on a run with no decisions is
  `None`, because "no forced actions" and "no decisions" are different facts.
- **Old logs stay readable.** Runs recorded before a field existed are still
  analyzable — `tool_success` falls back to the `Error:` prefix the loop has
  always written into a failed tool's result. A pre-rotation log that holds a
  whole night in one file reads exactly as it always did.

Logs rotate per boot, so a night is a set of files rather than one. Every
entry point here takes *several* — `analyze_files()`, and a CLI that accepts
paths, globs and directories — and merges them into one chronological stream,
with a per-file breakdown (`RunMeta.segments`) so the boots inside a merged
report stay countable instead of averaging into each other.
"""

from __future__ import annotations

import glob as globlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from pydantic import BaseModel, Field

# The decision provenance that means "the entity did not choose this" — the
# project's headline KPI is the fraction of decisions carrying it.
FORCED_PARSE_PATH = "circuit_breaker_forced"

# Appended to a decision's provenance when the entity chose a tool and the call
# was refused for unusable arguments. A suffix rather than a value, so it
# composes with whichever tier produced the choice (`structured`,
# `fallback_freeform`); matching it counts these decisions in logs written long
# before anything explained the refusal to the entity.
ARG_DOWNGRADE_SUFFIX = "+arg_downgrade_wait"

# Provenance values that are hardcoded pathways rather than model choices.
# `docs/observations/README.md` calls a finding routed through any of these
# mechanism-verified rather than behavioral.
MECHANISM_PARSE_PATHS: frozenset[str] = frozenset({
    FORCED_PARSE_PATH, "heuristic", "cooldown_redirect", "cooldown_wait",
    "intent_followup", "rate_limited_rest", "chat_response",
})

# Event types the background mind writes, and the identity mutations it makes.
BACKGROUND_SUBTYPES: tuple[str, ...] = (
    "cycle", "dream", "consolidation", "summary", "identity_reflection",
    "phase_failed",
)
IDENTITY_SUBTYPES: tuple[str, ...] = (
    "interest_added", "value_added", "narrative_updated", "trait_drifted",
    "interaction_recorded",
)

# `--since 90m` style windows for the watchdog and for slicing a long run.
_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhd]?)$", re.IGNORECASE)
_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "": 1.0}


# ── Report models ────────────────────────────────────────────────────────────


class LogSegment(BaseModel):
    """One log file's contribution to a merged analysis.

    With per-boot rotation each file is one boot, so a merged report's segments
    are its boots: how long each one lived, how many ticks it got through, and
    where its record is. A single-file analysis has exactly one segment, which
    is why the field is safe to read unconditionally.
    """

    path: str
    events: int = 0
    unparseable_lines: int = 0
    started_at: float | None = None
    ended_at: float | None = None
    duration_seconds: float | None = None
    ticks: int = 0
    first_tick: int | None = None
    last_tick: int | None = None


class RunMeta(BaseModel):
    """When the run happened and how big the log is."""

    source: str = ""
    """Human-readable description of what was analyzed — the path for one file,
    a count and the first/last name for a merge. `sources` is the exact list."""

    sources: list[str] = Field(default_factory=list)
    """Every log file that went into this report, in merge order."""

    segments: list[LogSegment] = Field(default_factory=list)
    """Per-file breakdown — one entry per boot, once logs rotate per boot."""

    events_total: int = 0
    events_unparseable: int = 0
    event_types: dict[str, int] = Field(default_factory=dict)
    started_at: float | None = None
    ended_at: float | None = None
    duration_seconds: float | None = None
    """Wall clock from the first event to the last, across every file merged —
    so for a multi-boot merge this *includes* the time the entity was down."""

    covered_seconds: float | None = None
    """Time actually covered by the logs: the sum of each file's own span. The
    difference from `duration_seconds` is downtime between boots, which is a
    fact about the night that a single merged span would hide."""

    entity_ids: list[str] = Field(default_factory=list)
    ticks: int = 0
    first_tick: int | None = None
    last_tick: int | None = None
    seconds_per_tick: float | None = None
    """Wall-clock seconds per tick. Temporal findings are tick-rate coupled —
    this is the number that converts ticks to seconds. Across a merge it is
    computed *within* segments and pooled, so the gaps between boots are not
    counted as time the entity spent ticking."""


class DecisionStats(BaseModel):
    """How decisions were produced. The headline KPI lives here."""

    total: int = 0
    by_parse_path: dict[str, int] = Field(default_factory=dict)
    by_action_type: dict[str, int] = Field(default_factory=dict)
    by_trigger: dict[str, int] = Field(default_factory=dict)
    forced_actions: int = 0
    forced_action_rate: float | None = None
    """Fraction of decisions with `parse_path=circuit_breaker_forced`. The
    project's one-line test of success; None when the run made no decisions."""
    structured_decisions: int = 0
    structured_rate: float | None = None
    mechanism_decisions: int = 0
    """Decisions produced by a hardcoded pathway rather than the model's choice
    — the denominator behind the observations taxonomy's behavioral claims."""
    rate_limited: int = 0
    arg_downgraded: int = 0
    """Decisions where the entity chose a tool and the call was refused for
    unusable arguments, becoming a WAIT. Counted from the `+arg_downgrade_wait`
    suffix the provenance has always carried, so runs recorded before the
    entity was told *why* are measured by the same number."""
    arg_downgraded_by_tool: dict[str, int] = Field(default_factory=dict)
    """Which tool each refusal was for — from the `decision.arg_downgraded`
    events this build plan added. Empty for older logs, where the substituted
    WAIT was all that was recorded and the chosen tool is genuinely unknown."""
    ticks_without_decision: int = 0


class GoalStats(BaseModel):
    """Whether wanting had an object, and what happened to the objects."""

    decisions_with_goal: int = 0
    decisions_without_goal: int = 0
    goal_tagged_rate: float | None = None
    distinct_goals_decided_for: int = 0
    spawned: int = 0
    spawns_suppressed: int = 0
    """Spawns the duplicate guard refused — a model repeating its spawn payload
    shows up here rather than as near-identical goals selection thrashes over."""
    selected: int = 0
    progress_events: int = 0
    actions_withheld: int = 0
    """Next actions left open because they asked for something to be RUN and
    the action described it instead — the doing-vs-describing gap, counted."""
    artifacts_run: int = 0
    """Runnable files an execution actually executed. The counterpart number:
    `actions_withheld` measures the substitution, this measures the real
    thing."""
    progress_restatements: int = 0
    """Progress entries whose written payload was the goal's own words handed
    back, and therefore not read as evidence about the world."""
    withheld_by_tool: dict[str, int] = Field(default_factory=dict)
    """Which tool was being used when a step was withheld — `write_file` and
    `journal` are the expected entries."""
    status_changes: dict[str, int] = Field(default_factory=dict)
    """`from->to` transition counts, e.g. `active->paused`."""
    spawn_origins: dict[str, int] = Field(default_factory=dict)
    """`llm_structured` / `heuristic_fallback` / `user_directive` — the goal
    layer's provenance."""


class DirectiveStats(BaseModel):
    """Whether the entity could be directed, and how it decided.

    Counts are counts, so zero is honest here — a run in which nobody spoke to
    the entity genuinely had no directives. What would be dishonest is folding
    a declined message into "detected", so the two verdicts stay separate and
    every outcome of a detected directive is named.
    """

    detected: int = 0
    declined: int = 0
    goals_spawned: int = 0
    duplicates_suppressed: int = 0
    detection_paths: dict[str, int] = Field(default_factory=dict)
    """`llm_structured` vs `heuristic_fallback` — the directive layer's
    provenance, counted over every message assessed."""

    outcomes: dict[str, int] = Field(default_factory=dict)
    """What became of each assessed message (`goal_spawned` /
    `duplicate_suppressed` / `not_a_directive` / `below_confidence`)."""


class DriveTrajectory(BaseModel):
    """One drive's course through the run, in wall-clock seconds."""

    name: str
    samples: int = 0
    first: float | None = None
    last: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    threshold_crossings: int = 0
    threshold: float | None = None
    seconds_above_threshold: float | None = None
    series: list[tuple[float, float]] = Field(default_factory=list)
    """`(seconds_since_run_start, value)`, downsampled. Seconds, never ticks:
    a trajectory in ticks silently changes shape when the cadence changes."""


class MoodStats(BaseModel):
    """Continuous affect. Labels are reported, but never as the measurement."""

    samples: int = 0
    valence: dict[str, float] = Field(default_factory=dict)
    arousal: dict[str, float] = Field(default_factory=dict)
    dominance: dict[str, float] = Field(default_factory=dict)
    discrete_means: dict[str, float] = Field(default_factory=dict)
    label_counts: dict[str, int] = Field(default_factory=dict)
    """Distribution of the loop's mood strings. These are threshold cuts of the
    continuous values above; a finding stated in labels alone is a bucket-
    boundary artifact (`docs/observations/README.md`)."""


class ToolStats(BaseModel):
    """What the entity did to the world, and how often it worked."""

    total_uses: int = 0
    successes: int = 0
    failures: int = 0
    unknown_outcome: int = 0
    failure_rate: float | None = None
    by_tool: dict[str, int] = Field(default_factory=dict)
    failures_by_tool: dict[str, int] = Field(default_factory=dict)
    failure_rate_by_tool: dict[str, float] = Field(default_factory=dict)
    uses_per_hour: float | None = None
    """Tool uses per hour of wall clock, over `meta.duration_seconds` — so
    across a merge of several boots it includes the time the entity was down.
    Deliberately: `safety.max_actions_per_hour` bounds actions per rolling
    wall-clock hour, and this is the number that compares to it. For the rate
    while it was actually running, divide `total_uses` by `covered_seconds`."""

    net_requests: int = 0
    net_requests_by_tool: dict[str, int] = Field(default_factory=dict)
    net_requests_by_host: dict[str, int] = Field(default_factory=dict)
    """Egress audit summary: every host the entity reached, and how often."""

    fetch_suppressed: int = 0
    """web_fetch calls refused because the page was already known dead. Counted
    separately from failures — a suppression made no request, so folding it in
    would inflate both the failure rate and the egress count. A run where this
    climbs is a run where the entity kept reaching for a page it had already
    been told about."""

    fetch_suppressed_by_url: dict[str, int] = Field(default_factory=dict)
    """Normalized URL → how often the entity reached for it after it died."""


class BackgroundStats(BaseModel):
    """The second, slower loop: what it produced while nobody was looking."""

    cycles: int = 0
    dreams: int = 0
    consolidations: int = 0
    summaries: int = 0
    identity_reflections: int = 0
    phase_failures: dict[str, int] = Field(default_factory=dict)
    dream_origins: dict[str, int] = Field(default_factory=dict)
    consolidation_origins: dict[str, int] = Field(default_factory=dict)
    concepts_added: int = 0
    relations_added: int = 0
    episodes_compressed: int = 0
    identity_mutations: int = 0
    identity_mutations_by_kind: dict[str, int] = Field(default_factory=dict)
    trait_drift_total: dict[str, float] = Field(default_factory=dict)
    """Net drift applied per trait across the run — identity's slowest, least
    reversible movement, summed from the mutation events' before/after values."""

    identity_rejections: int = 0
    """Proposed mutations refused before they were applied — placeholder text,
    or the reflection prompt's own example handed back (finding F5). Counted
    apart from `identity_mutations`, because a refusal changed nothing: folding
    it in would make a run that learned nothing about itself look like a run
    that revised itself repeatedly."""

    identity_rejections_by_reason: dict[str, int] = Field(default_factory=dict)
    identity_rejections_by_field: dict[str, int] = Field(default_factory=dict)


class MemoryStats(BaseModel):
    """What the memory stores refused, merged or compressed on the fly."""

    working_merges: int = 0
    """Working-memory adds absorbed by an item already held — the entity having
    the same thought again. Zero on runs written before the dedupe existed,
    which is honest: these are counts of things that happened, not a rate
    computed from an empty sample."""

    working_merges_by_type: dict[str, int] = Field(default_factory=dict)
    working_max_repeats: int = 0
    """The most times any single item recurred — how hard the entity circled."""


class ContinuityStats(BaseModel):
    """Whether the self survived its restarts (Phase 1's provenance fields)."""

    snapshots: int = 0
    snapshots_by_reason: dict[str, int] = Field(default_factory=dict)
    snapshot_failures: int = 0
    restores: int = 0
    restore_failures: int = 0
    fresh_starts_by_reason: dict[str, int] = Field(default_factory=dict)
    boots: int = 0
    resumed_boots: int = 0
    """Boots that restored a snapshot, as opposed to starting from nothing."""

    log_opens: int = 0
    """Processes that started writing into these logs (`log.opened` events).
    With rotation on it equals the number of files; in a *non*-rotated log it
    is how many boots share the one file — the question the archived run-003
    could not be asked. Zero for logs written before the event existed, which
    is honest: it is a count of things that happened, not a rate."""


class SafetyStats(BaseModel):
    """The rails, and the endpoints the run started against."""

    rate_limit_events: int = 0
    suppressed_tools: dict[str, int] = Field(default_factory=dict)
    kill_file_events: int = 0
    kill_file_phases: dict[str, int] = Field(default_factory=dict)
    llm_health_ok: int = 0
    llm_health_failed: int = 0
    llm_prewarm_ok: int = 0
    llm_prewarm_failed: int = 0


class RunAnalysis(BaseModel):
    """Everything `prometheus analyze` computes for one run."""

    meta: RunMeta = Field(default_factory=RunMeta)
    decisions: DecisionStats = Field(default_factory=DecisionStats)
    goals: GoalStats = Field(default_factory=GoalStats)
    directives: DirectiveStats = Field(default_factory=DirectiveStats)
    drives: list[DriveTrajectory] = Field(default_factory=list)
    mood: MoodStats = Field(default_factory=MoodStats)
    tools: ToolStats = Field(default_factory=ToolStats)
    background: BackgroundStats = Field(default_factory=BackgroundStats)
    memory: MemoryStats = Field(default_factory=MemoryStats)
    continuity: ContinuityStats = Field(default_factory=ContinuityStats)
    safety: SafetyStats = Field(default_factory=SafetyStats)
    warnings: list[str] = Field(default_factory=list)
    """Anything the reader had to tolerate: unreadable lines, missing fields,
    a log with no ticks at all. Silence here means the log was clean."""


# ── Reading ──────────────────────────────────────────────────────────────────


def parse_timestamp(value: Any) -> float | None:
    """Parse an event timestamp into a unix float. None when unusable."""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or not value:
        return None
    text = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def parse_duration(value: str) -> float:
    """Parse `90`, `90s`, `30m`, `4h`, `2d` into seconds.

    Raises:
        ValueError: If the string is not a duration.
    """
    match = _DURATION_RE.match(value.strip())
    if not match:
        raise ValueError(
            f"not a duration: {value!r} (use e.g. 90s, 30m, 4h, 2d)"
        )
    return float(match.group(1)) * _DURATION_UNITS[match.group(2).lower()]


def iter_events(
    path: str | Path,
    *,
    on_error: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream events from a JSONL log, skipping lines that will not parse.

    A run that was killed mid-write ends in a partial line; that must cost the
    last event, not the whole analysis.

    Args:
        path: Path to the JSONL event log.
        on_error: Optional list that receives one warning per bad line.

    Yields:
        One decoded event dict per readable line.
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                if on_error is not None:
                    on_error.append(f"line {number}: unparseable JSON ({exc.msg})")
                continue
            if isinstance(event, dict):
                yield event
            elif on_error is not None:
                on_error.append(f"line {number}: not a JSON object")


_GLOB_CHARS = "*?["


def resolve_log_paths(
    patterns: Iterable[str | Path],
    *,
    missing: list[str] | None = None,
) -> list[Path]:
    """Expand paths, globs and directories into the log files to analyze.

    Logs rotate per boot, so "the run" is usually several files. A pattern may
    be a plain path, a glob (`logs/events-2026*.jsonl` — expanded here, so it
    works whether or not the shell got to it first), or a directory (expanded
    to the `*.jsonl` files directly inside it).

    Matches are sorted lexically, which for boot-stamped names is chronological
    order; the merge sorts by timestamp anyway, so this only fixes tie-breaks
    and the order of the segment breakdown. Duplicates are dropped, keeping
    first mention, so passing both a glob and one of its members is harmless.

    Args:
        patterns: What the caller asked for.
        missing: Optional list that receives one entry per pattern that matched
            nothing — reported rather than raised, so eight good logs and one
            typo still produce a report.

    Returns:
        Existing log files, de-duplicated, in the order they should be read.
    """
    resolved: list[Path] = []
    seen: set[Path] = set()

    for pattern in patterns:
        text = str(pattern)
        candidate = Path(text)
        if candidate.is_dir():
            matches = sorted(candidate.glob("*.jsonl"))
        elif any(char in text for char in _GLOB_CHARS):
            matches = sorted(Path(p) for p in globlib.glob(text))
        elif candidate.exists():
            matches = [candidate]
        else:
            matches = []

        matches = [p for p in matches if p.is_file()]
        if not matches and missing is not None:
            missing.append(text)
        for match in matches:
            key = match.resolve() if match.exists() else match
            if key in seen:
                continue
            seen.add(key)
            resolved.append(match)

    return resolved


def _ordering_keys(stamps: list[float | None]) -> list[float]:
    """Sort keys for one file's events, filling in unparseable timestamps.

    An event whose timestamp will not parse still has a *place*: the line it
    was written on. It inherits the previous event's time (or the first known
    one, if it leads the file) so it stays with its neighbours instead of
    migrating to one end of a merged night. A file with no usable timestamps
    at all sorts after everything that has one, in file order — it cannot be
    placed in time, and guessing where it belongs would be worse than saying
    so, which `warnings` does.
    """
    keys: list[float] = []
    last: float | None = None
    for stamp in stamps:
        if stamp is not None:
            last = stamp
        keys.append(last if last is not None else math.inf)

    # Backfill the leading run of unknowns with the first known timestamp.
    first_known = next((s for s in stamps if s is not None), None)
    if first_known is not None:
        for index, stamp in enumerate(stamps):
            if stamp is not None:
                break
            keys[index] = first_known
    return keys


# ── Analysis ─────────────────────────────────────────────────────────────────


def analyze_file(
    path: str | Path,
    *,
    since: float | None = None,
    series_points: int = 60,
) -> RunAnalysis:
    """Analyze a single JSONL event log on disk.

    Args:
        path: Path to the log.
        since: Unix timestamp; events older than this are ignored (the
            watchdog's rolling window).
        series_points: Maximum points per drive trajectory.

    Returns:
        The run's statistics. Never raises for log-content reasons; a missing
        file raises `FileNotFoundError`, which is a caller error, not a log one.
    """
    return analyze_files([path], since=since, series_points=series_points)


def analyze_files(
    paths: Iterable[str | Path],
    *,
    since: float | None = None,
    series_points: int = 60,
) -> RunAnalysis:
    """Analyze one or more event logs as a single run.

    Since logs rotate per boot, a night is a set of files. They are merged into
    one chronological stream — by event timestamp, not by file order, so logs
    handed over in any order (or shipped off-box out of order) still read
    correctly — and every statistic is then computed exactly as it is for one
    file. `meta.segments` keeps the per-file breakdown, so the boots inside the
    merge stay visible rather than averaging into one long run.

    Args:
        paths: The log files, in the order they should be read.
        since: Unix timestamp; older events are ignored.
        series_points: Maximum points per drive trajectory.

    Returns:
        The merged run's statistics.
    """
    files = [Path(p) for p in paths]
    label_files = len(files) > 1
    warnings: list[str] = []
    segments: list[LogSegment] = []
    stream: list[tuple[float, int, int, dict[str, Any]]] = []

    for file_index, path in enumerate(files):
        file_warnings: list[str] = []
        events = list(iter_events(path, on_error=file_warnings))
        stamps = [parse_timestamp(event.get("timestamp")) for event in events]
        keys = _ordering_keys(stamps)
        segment = LogSegment(path=str(path), unparseable_lines=len(file_warnings))

        for line_index, event in enumerate(events):
            stamp = stamps[line_index]
            if since is not None and (stamp is None or stamp < since):
                continue
            stream.append((keys[line_index], file_index, line_index, event))
            segment.events += 1
            if stamp is not None:
                if segment.started_at is None or stamp < segment.started_at:
                    segment.started_at = stamp
                if segment.ended_at is None or stamp > segment.ended_at:
                    segment.ended_at = stamp
            if event.get("event_type") == "consciousness.tick":
                segment.ticks += 1
                data = event.get("data")
                number = data.get("tick_number") if isinstance(data, dict) else None
                if isinstance(number, int) and not isinstance(number, bool):
                    segment.first_tick = (
                        number if segment.first_tick is None
                        else min(segment.first_tick, number)
                    )
                    segment.last_tick = (
                        number if segment.last_tick is None
                        else max(segment.last_tick, number)
                    )

        if segment.started_at is not None and segment.ended_at is not None:
            segment.duration_seconds = round(segment.ended_at - segment.started_at, 3)
        segments.append(segment)
        warnings.extend(
            f"{path.name}: {warning}" if label_files else warning
            for warning in file_warnings
        )

    stream.sort(key=lambda item: (item[0], item[1], item[2]))
    analysis = analyze_events(
        [event for _, _, _, event in stream], series_points=series_points,
    )

    meta = analysis.meta
    meta.sources = [str(path) for path in files]
    meta.segments = segments
    meta.source = _describe_sources(files)
    meta.events_unparseable = sum(segment.unparseable_lines for segment in segments)
    _apply_segment_timing(meta, segments)
    analysis.warnings = warnings + _merge_warnings(segments) + analysis.warnings
    return analysis


def _describe_sources(files: list[Path]) -> str:
    """One line naming what was analyzed, for the report header and `--json`."""
    if not files:
        return ""
    if len(files) == 1:
        return str(files[0])
    return f"{len(files)} logs ({files[0].name} … {files[-1].name})"


def _apply_segment_timing(meta: RunMeta, segments: list[LogSegment]) -> None:
    """Restate cadence and coverage from the per-file spans.

    For one file this changes nothing. Across a merge it stops the gaps between
    boots from being counted as time the entity spent ticking: `covered_seconds`
    is what the logs actually witnessed, and `seconds_per_tick` pools the
    intervals *inside* each boot instead of dividing a whole night by its ticks.
    """
    spans = [
        segment.duration_seconds for segment in segments
        if segment.duration_seconds is not None
    ]
    if spans:
        meta.covered_seconds = round(sum(spans), 3)

    if len(segments) <= 1:
        return

    seconds = sum(
        segment.duration_seconds for segment in segments
        if segment.duration_seconds and segment.ticks > 1
    )
    intervals = sum(
        segment.ticks - 1 for segment in segments
        if segment.duration_seconds and segment.ticks > 1
    )
    meta.seconds_per_tick = round(seconds / intervals, 3) if intervals else None


def _merge_warnings(segments: list[LogSegment]) -> list[str]:
    """Data-quality facts that only a multi-file merge can notice."""
    warnings: list[str] = []
    timed = [
        segment for segment in segments
        if segment.started_at is not None and segment.ended_at is not None
    ]
    ordered = sorted(timed, key=lambda segment: segment.started_at or 0.0)
    for earlier, later in zip(ordered, ordered[1:]):
        if (later.started_at or 0.0) < (earlier.ended_at or 0.0):
            warnings.append(
                f"logs overlap in time: {Path(earlier.path).name} and "
                f"{Path(later.path).name} were written concurrently — two "
                "processes may have been running against one entity"
            )
    for segment in segments:
        if segment.events and segment.started_at is None:
            warnings.append(
                f"{Path(segment.path).name}: no event carried a parseable "
                "timestamp; its events sort after everything that did"
            )
    return warnings


def analyze_events(
    events: Iterable[dict[str, Any]],
    *,
    since: float | None = None,
    series_points: int = 60,
) -> RunAnalysis:
    """Compute a run's statistics from decoded events.

    This is the importable half: the CLI, the watchdog and the tests all come
    through here, so there is exactly one definition of every statistic.
    """
    analysis = RunAnalysis()
    accumulator = _Accumulator(series_points=series_points)

    for event in events:
        if not isinstance(event, dict):
            analysis.meta.events_unparseable += 1
            continue
        timestamp = parse_timestamp(event.get("timestamp"))
        if since is not None and (timestamp is None or timestamp < since):
            continue
        accumulator.consume(event, timestamp)

    accumulator.finish(analysis)
    return analysis


class _Accumulator:
    """Mutable state for one pass over a log. Not part of the public API."""

    def __init__(self, series_points: int = 60) -> None:
        self.series_points = max(1, series_points)
        self.meta = RunMeta()
        self.decisions = DecisionStats()
        self.goals = GoalStats()
        self.directives = DirectiveStats()
        self.mood = MoodStats()
        self.tools = ToolStats()
        self.background = BackgroundStats()
        self.memory = MemoryStats()
        self.continuity = ContinuityStats()
        self.safety = SafetyStats()
        self.warnings: list[str] = []

        self._entities: set[str] = set()
        self._goal_ids: set[str] = set()
        self._drive_samples: dict[str, list[tuple[float | None, float]]] = {}
        self._drive_thresholds: dict[str, float] = {}
        self._drive_crossings: dict[str, int] = {}
        self._valence: list[float] = []
        self._arousal: list[float] = []
        self._dominance: list[float] = []
        self._discrete: dict[str, list[float]] = {}
        self._tick_numbers: list[int] = []

    # ── Dispatch ──────────────────────────────────────────────────────────

    def consume(self, event: dict[str, Any], timestamp: float | None) -> None:
        """Fold one event into the running statistics."""
        event_type = str(event.get("event_type", "") or "unknown")
        self.meta.events_total += 1
        self.meta.event_types[event_type] = self.meta.event_types.get(event_type, 0) + 1

        entity = event.get("entity_id")
        if isinstance(entity, str) and entity:
            self._entities.add(entity)

        if timestamp is not None:
            if self.meta.started_at is None or timestamp < self.meta.started_at:
                self.meta.started_at = timestamp
            if self.meta.ended_at is None or timestamp > self.meta.ended_at:
                self.meta.ended_at = timestamp

        data = event.get("data")
        data = data if isinstance(data, dict) else {}

        if event_type == "consciousness.tick":
            self._consume_tick(event, data, timestamp)
        elif event_type.startswith("drive."):
            self._consume_drive_event(event_type, data)
        elif event_type.startswith("goal."):
            self._consume_goal_event(event_type, event, data)
        elif event_type.startswith("directive."):
            self._consume_directive_event(event_type, data)
        elif event_type.startswith("decision."):
            self._consume_decision_event(event_type, data)
        elif event_type.startswith("background."):
            self._consume_background_event(event_type, data)
        elif event_type.startswith("identity."):
            self._consume_identity_event(event_type, event, data)
        elif event_type.startswith("self_state."):
            self._consume_self_state_event(event_type, data)
        elif event_type.startswith("safety."):
            self._consume_safety_event(event_type, data)
        elif event_type.startswith("memory."):
            self._consume_memory_event(event_type, data)
        elif event_type.startswith("tool."):
            self._consume_tool_event(event_type, data)
        elif event_type == "log.opened":
            # One per process that wrote into this log. With rotation that is
            # one per file; without it, it is how many boots share the file.
            self.continuity.log_opens += 1
        elif event_type == "net_request":
            self._consume_net_request(data)
        elif event_type in ("llm.health", "llm.prewarm"):
            self._consume_llm_event(event_type, event, data)

    # ── Ticks: decisions, goals, drives, mood, tools ───────────────────────

    def _consume_tick(
        self, event: dict[str, Any], data: dict[str, Any], timestamp: float | None,
    ) -> None:
        self.meta.ticks += 1

        tick_number = data.get("tick_number")
        if isinstance(tick_number, int):
            self._tick_numbers.append(tick_number)

        state = event.get("state_after")
        state = state if isinstance(state, dict) else {}

        # A tick's own timestamp is the state's when it has one: the log line's
        # timestamp is written after the tick's work, the state's is taken
        # during it, and the second is the better clock for a trajectory.
        sample_time = state.get("timestamp")
        sample_time = float(sample_time) if isinstance(sample_time, (int, float)) else timestamp

        drives = data.get("drives")
        if not isinstance(drives, dict):
            drives = state.get("drives") if isinstance(state.get("drives"), dict) else {}
        for name, value in (drives or {}).items():
            if isinstance(value, (int, float)):
                self._drive_samples.setdefault(str(name), []).append(
                    (sample_time, float(value)),
                )

        emotions = state.get("emotions")
        if isinstance(emotions, dict):
            self._consume_emotions(emotions)
        mood_label = state.get("mood")
        if isinstance(mood_label, str) and mood_label:
            self.mood.label_counts[mood_label] = self.mood.label_counts.get(mood_label, 0) + 1

        trigger = event.get("trigger")
        if isinstance(trigger, str) and trigger:
            self.decisions.by_trigger[trigger] = self.decisions.by_trigger.get(trigger, 0) + 1

        decision = data.get("decision")
        decision = decision if isinstance(decision, dict) else None
        parse_path = data.get("parse_path")
        if not parse_path and decision:
            parse_path = decision.get("parse_path")

        if decision is None and not parse_path:
            self.decisions.ticks_without_decision += 1
            return

        self.decisions.total += 1
        path = str(parse_path or "unrecorded")
        self.decisions.by_parse_path[path] = self.decisions.by_parse_path.get(path, 0) + 1
        if path == FORCED_PARSE_PATH:
            self.decisions.forced_actions += 1
        if path == "structured":
            self.decisions.structured_decisions += 1
        if path in MECHANISM_PARSE_PATHS:
            self.decisions.mechanism_decisions += 1
        if path == "rate_limited_rest":
            self.decisions.rate_limited += 1
        if path.endswith(ARG_DOWNGRADE_SUFFIX):
            self.decisions.arg_downgraded += 1

        action_type = data.get("action") or (decision or {}).get("action_type")
        if action_type:
            key = str(action_type)
            self.decisions.by_action_type[key] = self.decisions.by_action_type.get(key, 0) + 1

        goal_id = data.get("goal_id") or (decision or {}).get("goal_id")
        if goal_id:
            self.goals.decisions_with_goal += 1
            self._goal_ids.add(str(goal_id))
        else:
            self.goals.decisions_without_goal += 1

        self._consume_tool_use(data, decision, action_type)

    def _consume_emotions(self, emotions: dict[str, Any]) -> None:
        """Record the continuous affect values — the measurement, not labels."""
        recorded = False
        for key, bucket in (
            ("valence", self._valence),
            ("arousal", self._arousal),
            ("dominance", self._dominance),
        ):
            value = emotions.get(key)
            if isinstance(value, (int, float)):
                bucket.append(float(value))
                recorded = True
        for key, value in emotions.items():
            if key in ("valence", "arousal", "dominance"):
                continue
            if isinstance(value, (int, float)):
                self._discrete.setdefault(str(key), []).append(float(value))
        if recorded:
            self.mood.samples += 1

    def _consume_tool_use(
        self,
        data: dict[str, Any],
        decision: dict[str, Any] | None,
        action_type: Any,
    ) -> None:
        """Count one tick's tool use and whether it worked."""
        tool_name = data.get("tool_name") or (decision or {}).get("tool_name")
        if str(action_type or "") != "tool_use" or not tool_name:
            return

        tool = str(tool_name)
        self.tools.total_uses += 1
        self.tools.by_tool[tool] = self.tools.by_tool.get(tool, 0) + 1

        success = data.get("tool_success")
        if success is None:
            # Logs written before `tool_success` existed: the loop has always
            # written a failed tool's result as "Error: ...".
            result = data.get("result")
            if isinstance(result, str) and result:
                success = not result.lstrip().startswith("Error:")

        if success is True:
            self.tools.successes += 1
        elif success is False:
            self.tools.failures += 1
            self.tools.failures_by_tool[tool] = self.tools.failures_by_tool.get(tool, 0) + 1
        else:
            self.tools.unknown_outcome += 1

    # ── Other event families ──────────────────────────────────────────────

    def _consume_drive_event(self, event_type: str, data: dict[str, Any]) -> None:
        name = data.get("drive")
        if not isinstance(name, str) or not name:
            return
        threshold = data.get("threshold")
        if isinstance(threshold, (int, float)):
            self._drive_thresholds[name] = float(threshold)
        if event_type == "drive.threshold_crossed":
            self._drive_crossings[name] = self._drive_crossings.get(name, 0) + 1

    def _consume_goal_event(
        self, event_type: str, event: dict[str, Any], data: dict[str, Any],
    ) -> None:
        subtype = event_type.split(".", 1)[1]
        goal_id = data.get("goal_id")
        if isinstance(goal_id, str) and goal_id:
            self._goal_ids.add(goal_id)

        if subtype == "spawned":
            self.goals.spawned += 1
            after = event.get("state_after")
            origin = (after or {}).get("origin") if isinstance(after, dict) else None
            origin = origin or data.get("origin") or data.get("reason") or "unknown"
            key = str(origin)
            self.goals.spawn_origins[key] = self.goals.spawn_origins.get(key, 0) + 1
        elif subtype == "spawn_suppressed":
            self.goals.spawns_suppressed += 1
        elif subtype == "selected":
            self.goals.selected += 1
        elif subtype == "progress":
            self.goals.progress_events += 1
            self._consume_goal_progress(data)
        elif subtype == "status_changed":
            before = event.get("state_before")
            after = event.get("state_after")
            old = (before or {}).get("status", "?") if isinstance(before, dict) else "?"
            new = (after or {}).get("status", "?") if isinstance(after, dict) else "?"
            key = f"{old}->{new}"
            self.goals.status_changes[key] = self.goals.status_changes.get(key, 0) + 1

    def _consume_goal_progress(self, data: dict[str, Any]) -> None:
        """Count the doing-vs-describing fields on a `goal.progress` event.

        Read from the event's top-level Phase-D keys with the progress entry as
        the fallback, so a log written by either shape counts the same. Logs
        from before Phase D carry neither and report zero — honest, because
        these are counts of things that happened, not rates computed from an
        empty sample.
        """
        entry = data.get("entry")
        entry = entry if isinstance(entry, dict) else {}

        def field(name: str) -> list[Any]:
            value = data.get(name)
            if not isinstance(value, list):
                value = entry.get(name)
            return value if isinstance(value, list) else []

        withheld = field("actions_withheld")
        if withheld:
            self.goals.actions_withheld += len(withheld)
            tool = str(data.get("tool_name") or "unknown")
            self.goals.withheld_by_tool[tool] = (
                self.goals.withheld_by_tool.get(tool, 0) + 1
            )
        self.goals.artifacts_run += len(field("artifacts_run"))

        evidence = data.get("evidence_path") or entry.get("evidence_path")
        if evidence == "restatement_excluded":
            self.goals.progress_restatements += 1

    def _consume_directive_event(
        self, event_type: str, data: dict[str, Any],
    ) -> None:
        subtype = event_type.split(".", 1)[1]
        path = str(data.get("detection_path") or data.get("reason") or "unknown")
        self.directives.detection_paths[path] = (
            self.directives.detection_paths.get(path, 0) + 1
        )
        outcome = str(data.get("outcome") or "unknown")
        self.directives.outcomes[outcome] = (
            self.directives.outcomes.get(outcome, 0) + 1
        )

        if subtype == "detected":
            self.directives.detected += 1
            if outcome == "goal_spawned":
                self.directives.goals_spawned += 1
            elif outcome == "duplicate_suppressed":
                self.directives.duplicates_suppressed += 1
        elif subtype == "declined":
            self.directives.declined += 1

    def _consume_decision_event(
        self, event_type: str, data: dict[str, Any],
    ) -> None:
        """Count what a decision was refused for, per tool.

        The count itself comes from the tick's `parse_path` suffix, which every
        run has always written; this only adds the attribution, which the
        substituted WAIT destroys. Counting refusals here instead would make
        pre-existing runs look like they had none.
        """
        if event_type.split(".", 1)[1] != "arg_downgraded":
            return
        tool = str(data.get("tool_name") or "unknown")
        self.decisions.arg_downgraded_by_tool[tool] = (
            self.decisions.arg_downgraded_by_tool.get(tool, 0) + 1
        )

    def _consume_background_event(self, event_type: str, data: dict[str, Any]) -> None:
        subtype = event_type.split(".", 1)[1]
        outputs = data.get("outputs")
        outputs = outputs if isinstance(outputs, dict) else {}
        reason = str(data.get("reason", "") or "unknown")

        if subtype == "cycle":
            self.background.cycles += 1
        elif subtype == "dream":
            self.background.dreams += 1
            origin = str(data.get("origin") or reason)
            self.background.dream_origins[origin] = (
                self.background.dream_origins.get(origin, 0) + 1
            )
        elif subtype == "consolidation":
            self.background.consolidations += 1
            origin = str(data.get("origin") or reason)
            self.background.consolidation_origins[origin] = (
                self.background.consolidation_origins.get(origin, 0) + 1
            )
            self.background.concepts_added += _as_int(outputs.get("concepts_added"))
            self.background.relations_added += _as_int(outputs.get("relations_added"))
        elif subtype == "summary":
            self.background.summaries += 1
            inputs = data.get("inputs")
            inputs = inputs if isinstance(inputs, dict) else {}
            self.background.episodes_compressed += _as_int(inputs.get("episode_count"))
        elif subtype == "identity_reflection":
            self.background.identity_reflections += 1
        elif subtype == "phase_failed":
            phase = str(data.get("phase") or reason)
            self.background.phase_failures[phase] = (
                self.background.phase_failures.get(phase, 0) + 1
            )

    def _consume_identity_event(
        self, event_type: str, event: dict[str, Any], data: dict[str, Any],
    ) -> None:
        kind = event_type.split(".", 1)[1]
        # A rejection is not a mutation: nothing was applied, and counting it
        # as one would report a run that refused junk as a run that revised
        # itself. It gets its own counters instead.
        if kind == "mutation_rejected":
            self.background.identity_rejections += 1
            reason = str(data.get("rejection_reason") or "unknown")
            field = str(data.get("field") or "unknown")
            self.background.identity_rejections_by_reason[reason] = (
                self.background.identity_rejections_by_reason.get(reason, 0) + 1
            )
            self.background.identity_rejections_by_field[field] = (
                self.background.identity_rejections_by_field.get(field, 0) + 1
            )
            return

        self.background.identity_mutations += 1
        self.background.identity_mutations_by_kind[kind] = (
            self.background.identity_mutations_by_kind.get(kind, 0) + 1
        )
        if kind != "trait_drifted":
            return

        field = data.get("field")
        before = event.get("state_before")
        after = event.get("state_after")
        if not isinstance(field, str) or not isinstance(before, dict) or not isinstance(after, dict):
            return
        old, new = before.get(field), after.get(field)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            self.background.trait_drift_total[field] = round(
                self.background.trait_drift_total.get(field, 0.0) + (float(new) - float(old)), 6,
            )

    def _consume_self_state_event(self, event_type: str, data: dict[str, Any]) -> None:
        subtype = event_type.split(".", 1)[1]
        reason = str(data.get("reason", "") or "unknown")

        if subtype == "snapshot":
            self.continuity.snapshots += 1
            self.continuity.snapshots_by_reason[reason] = (
                self.continuity.snapshots_by_reason.get(reason, 0) + 1
            )
        elif subtype == "snapshot_failed":
            self.continuity.snapshot_failures += 1
        elif subtype == "restored":
            self.continuity.restores += 1
            self.continuity.boots += 1
            self.continuity.resumed_boots += 1
        elif subtype == "restore_failed":
            self.continuity.restore_failures += 1
            self.continuity.boots += 1
        elif subtype == "fresh_start":
            self.continuity.boots += 1
            self.continuity.fresh_starts_by_reason[reason] = (
                self.continuity.fresh_starts_by_reason.get(reason, 0) + 1
            )

    def _consume_safety_event(self, event_type: str, data: dict[str, Any]) -> None:
        subtype = event_type.split(".", 1)[1]
        if subtype == "rate_limited":
            self.safety.rate_limit_events += 1
            tool = data.get("suppressed_tool")
            if isinstance(tool, str) and tool:
                self.safety.suppressed_tools[tool] = (
                    self.safety.suppressed_tools.get(tool, 0) + 1
                )
        elif subtype == "kill_file":
            self.safety.kill_file_events += 1
            phase = str(data.get("reason", "") or "unknown")
            self.safety.kill_file_phases[phase] = (
                self.safety.kill_file_phases.get(phase, 0) + 1
            )

    def _consume_tool_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Tool-layer refusals: actions the loop declined to run on its own
        evidence, which leave no trace in the tick's tool counts because no
        tool ran."""
        subtype = event_type.split(".", 1)[1]
        if subtype == "fetch_suppressed":
            self.tools.fetch_suppressed += 1
            url = data.get("url_key") or data.get("url")
            if isinstance(url, str) and url:
                self.tools.fetch_suppressed_by_url[url] = (
                    self.tools.fetch_suppressed_by_url.get(url, 0) + 1
                )

    def _consume_memory_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Memory-layer merges: items the entity produced that never joined its
        context because it was already holding them."""
        subtype = event_type.split(".", 1)[1]
        if subtype != "working_deduped":
            return
        self.memory.working_merges += 1
        item_type = data.get("item_type")
        if isinstance(item_type, str) and item_type:
            self.memory.working_merges_by_type[item_type] = (
                self.memory.working_merges_by_type.get(item_type, 0) + 1
            )
        repeats = data.get("repeats")
        if isinstance(repeats, int):
            self.memory.working_max_repeats = max(
                self.memory.working_max_repeats, repeats,
            )

    def _consume_net_request(self, data: dict[str, Any]) -> None:
        self.tools.net_requests += 1
        tool = data.get("tool")
        if isinstance(tool, str) and tool:
            self.tools.net_requests_by_tool[tool] = (
                self.tools.net_requests_by_tool.get(tool, 0) + 1
            )
        host = data.get("host")
        if isinstance(host, str) and host:
            self.tools.net_requests_by_host[host] = (
                self.tools.net_requests_by_host.get(host, 0) + 1
            )

    def _consume_llm_event(
        self, event_type: str, event: dict[str, Any], data: dict[str, Any],
    ) -> None:
        outcome = event.get("outcome")
        ok = outcome == "ok" if isinstance(outcome, str) else bool(data.get("ok"))
        if event_type == "llm.health":
            if ok:
                self.safety.llm_health_ok += 1
            else:
                self.safety.llm_health_failed += 1
        else:
            if ok:
                self.safety.llm_prewarm_ok += 1
            else:
                self.safety.llm_prewarm_failed += 1

    # ── Derivations ───────────────────────────────────────────────────────

    def finish(self, analysis: RunAnalysis) -> None:
        """Compute rates and trajectories, then fill in the report."""
        meta = self.meta
        meta.entity_ids = sorted(self._entities)
        if meta.started_at is not None and meta.ended_at is not None:
            meta.duration_seconds = round(meta.ended_at - meta.started_at, 3)
        if self._tick_numbers:
            meta.first_tick = min(self._tick_numbers)
            meta.last_tick = max(self._tick_numbers)
        if meta.duration_seconds and meta.ticks > 1:
            # Ticks span (n-1) intervals; using n would understate the cadence.
            meta.seconds_per_tick = round(meta.duration_seconds / (meta.ticks - 1), 3)

        decisions = self.decisions
        if decisions.total:
            decisions.forced_action_rate = round(decisions.forced_actions / decisions.total, 4)
            decisions.structured_rate = round(
                decisions.structured_decisions / decisions.total, 4,
            )

        goals = self.goals
        tagged_total = goals.decisions_with_goal + goals.decisions_without_goal
        if tagged_total:
            goals.goal_tagged_rate = round(goals.decisions_with_goal / tagged_total, 4)
        goals.distinct_goals_decided_for = len(self._goal_ids)

        tools = self.tools
        graded = tools.successes + tools.failures
        if graded:
            tools.failure_rate = round(tools.failures / graded, 4)
        for tool, uses in tools.by_tool.items():
            failures = tools.failures_by_tool.get(tool, 0)
            if uses:
                tools.failure_rate_by_tool[tool] = round(failures / uses, 4)
        if meta.duration_seconds and meta.duration_seconds > 0:
            tools.uses_per_hour = round(tools.total_uses / (meta.duration_seconds / 3600.0), 3)

        mood = self.mood
        mood.valence = _describe(self._valence)
        mood.arousal = _describe(self._arousal)
        mood.dominance = _describe(self._dominance)
        mood.discrete_means = {
            name: round(sum(values) / len(values), 4)
            for name, values in sorted(self._discrete.items())
            if values
        }

        analysis.meta = meta
        analysis.decisions = decisions
        analysis.goals = goals
        analysis.directives = self.directives
        analysis.mood = mood
        analysis.tools = tools
        analysis.background = self.background
        analysis.memory = self.memory
        analysis.continuity = self.continuity
        analysis.safety = self.safety
        analysis.drives = self._build_trajectories()
        analysis.warnings = self.warnings + self._late_warnings(analysis)

    def _build_trajectories(self) -> list[DriveTrajectory]:
        """Turn raw drive samples into per-drive trajectories in seconds."""
        start = self.meta.started_at
        trajectories: list[DriveTrajectory] = []

        for name in sorted(self._drive_samples):
            samples = self._drive_samples[name]
            values = [value for _, value in samples]
            threshold = self._drive_thresholds.get(name)
            trajectory = DriveTrajectory(
                name=name,
                samples=len(values),
                first=round(values[0], 4),
                last=round(values[-1], 4),
                minimum=round(min(values), 4),
                maximum=round(max(values), 4),
                mean=round(sum(values) / len(values), 4),
                threshold_crossings=self._drive_crossings.get(name, 0),
                threshold=threshold,
            )

            timed = [(t, v) for t, v in samples if t is not None]
            if timed and start is not None:
                trajectory.series = _downsample(
                    [(round(t - start, 3), round(v, 4)) for t, v in timed],
                    self.series_points,
                )
                if threshold is not None:
                    trajectory.seconds_above_threshold = round(
                        _seconds_above(timed, threshold), 3,
                    )
            trajectories.append(trajectory)

        return trajectories

    def _late_warnings(self, analysis: RunAnalysis) -> list[str]:
        """Facts about the log the reader should not have to notice alone."""
        warnings: list[str] = []
        if analysis.meta.events_total == 0:
            warnings.append("log contains no events")
            return warnings
        if analysis.meta.ticks == 0:
            warnings.append(
                "log contains no consciousness.tick events — decision, drive "
                "and mood statistics are empty"
            )
        if analysis.meta.started_at is None:
            warnings.append(
                "no event carried a parseable timestamp — wall-clock statistics "
                "are unavailable"
            )
        if analysis.tools.unknown_outcome:
            warnings.append(
                f"{analysis.tools.unknown_outcome} tool uses have no recorded "
                "outcome (log predates `tool_success`); failure rate excludes them"
            )
        if analysis.decisions.by_parse_path.get("unrecorded"):
            warnings.append(
                f"{analysis.decisions.by_parse_path['unrecorded']} decisions "
                "carry no parse_path"
            )
        return warnings


# ── Small helpers ────────────────────────────────────────────────────────────


def _as_int(value: Any) -> int:
    """Coerce a payload number to int; 0 for anything else."""
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _percentile(ordered: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an already-sorted series."""
    index = int(round(fraction * (len(ordered) - 1)))
    return ordered[min(len(ordered) - 1, max(0, index))]


def _describe(values: list[float]) -> dict[str, float]:
    """Summary statistics for a continuous series (empty for no samples)."""
    if not values:
        return {}
    ordered = sorted(values)
    count = len(ordered)
    mean = sum(ordered) / count
    variance = sum((v - mean) ** 2 for v in ordered) / count
    middle = count // 2
    median = (
        ordered[middle] if count % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "count": count,
        "mean": round(mean, 4),
        "median": round(median, 4),
        "stdev": round(math.sqrt(variance), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "p10": round(_percentile(ordered, 0.10), 4),
        "p90": round(_percentile(ordered, 0.90), 4),
    }


def _downsample(
    series: list[tuple[float, float]], points: int,
) -> list[tuple[float, float]]:
    """Thin a series to at most `points` samples, keeping first and last."""
    if len(series) <= points:
        return series
    step = (len(series) - 1) / (points - 1) if points > 1 else len(series)
    thinned = [series[min(len(series) - 1, int(round(i * step)))] for i in range(points)]
    if thinned[-1] != series[-1]:
        thinned[-1] = series[-1]
    return thinned


def _seconds_above(samples: list[tuple[float, float]], threshold: float) -> float:
    """Wall-clock seconds a drive spent at or above its threshold.

    Each sample holds until the next one — the loop's cadence is variable, so
    counting ticks above threshold would weigh a 1-second tick the same as a
    30-second one.
    """
    total = 0.0
    for (t0, value), (t1, _) in zip(samples, samples[1:]):
        if value >= threshold and t1 > t0:
            total += t1 - t0
    return total


# ── Text report ──────────────────────────────────────────────────────────────


SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], low: float = 0.0, high: float = 1.0) -> str:
    """Render a series as a one-line unicode sparkline."""
    if not values:
        return ""
    span = high - low or 1.0
    out = []
    for value in values:
        position = (value - low) / span
        index = int(round(position * (len(SPARK_CHARS) - 1)))
        out.append(SPARK_CHARS[min(len(SPARK_CHARS) - 1, max(0, index))])
    return "".join(out)


def format_report(analysis: RunAnalysis, *, width: int = 78) -> str:
    """Render a run analysis as a human-readable report."""
    lines: list[str] = []

    def heading(text: str) -> None:
        lines.append("")
        lines.append(text)
        lines.append("─" * min(width, max(len(text), 12)))

    def rate(value: float | None, digits: int = 1) -> str:
        return "n/a" if value is None else f"{value * 100:.{digits}f}%"

    meta = analysis.meta
    lines.append("═" * width)
    lines.append(f"PROMETHEUS RUN ANALYSIS — {meta.source or 'events'}")
    lines.append("═" * width)
    lines.append(f"events           {meta.events_total} across {len(meta.event_types)} types")
    if meta.started_at is not None:
        lines.append(f"started          {_iso(meta.started_at)}")
        lines.append(f"ended            {_iso(meta.ended_at)}")
    lines.append(f"duration         {_duration(meta.duration_seconds)}")
    if len(meta.segments) > 1 and meta.covered_seconds is not None:
        lines.append(
            f"logged           {_duration(meta.covered_seconds)} across "
            f"{len(meta.segments)} logs"
            + (
                f" ({_duration(round(meta.duration_seconds - meta.covered_seconds, 3))} "
                "between them)"
                if meta.duration_seconds is not None else ""
            )
        )
    lines.append(
        f"ticks            {meta.ticks}"
        + (f" (#{meta.first_tick}–#{meta.last_tick})" if meta.first_tick is not None else "")
        + (f", {meta.seconds_per_tick:.2f}s/tick" if meta.seconds_per_tick else "")
    )
    if meta.entity_ids:
        lines.append(f"entities         {', '.join(meta.entity_ids)}")

    if len(meta.segments) > 1:
        heading("LOGS MERGED (one file per boot)")
        for segment in meta.segments:
            span = (
                f"{_iso(segment.started_at)[:19].replace('T', ' ')}Z "
                f"+{_duration(segment.duration_seconds)}"
                if segment.started_at is not None else "no timestamps"
            )
            ticks = (
                f"{segment.ticks} ticks #{segment.first_tick}–#{segment.last_tick}"
                if segment.first_tick is not None else f"{segment.ticks} ticks"
            )
            lines.append(
                f"  {Path(segment.path).name:<30} {segment.events:>5} ev  "
                f"{ticks:<20} {span}"
            )

    decisions = analysis.decisions
    heading("DECISIONS")
    lines.append(f"total            {decisions.total}")
    lines.append(
        f"FORCED-ACTION RATE   {rate(decisions.forced_action_rate, 2)}  "
        f"({decisions.forced_actions}/{decisions.total} circuit_breaker_forced)"
    )
    lines.append(
        f"structured           {rate(decisions.structured_rate, 2)}  "
        f"({decisions.structured_decisions} model-chosen)"
    )
    lines.append(
        f"hardcoded pathways   {decisions.mechanism_decisions}  "
        f"(mechanism-verified, not behavioral — see docs/observations/)"
    )
    if decisions.rate_limited:
        lines.append(f"rate-limited rests   {decisions.rate_limited}")
    if decisions.arg_downgraded:
        lines.append(
            f"arg-downgraded       {decisions.arg_downgraded}  "
            f"(chose a tool, the call was refused for unusable args)"
        )
        lines.extend(
            _counter_lines(
                "  downgraded by tool", decisions.arg_downgraded_by_tool,
            )
        )
    lines.append(f"ticks with no decision {decisions.ticks_without_decision}")
    lines.extend(_counter_lines("by parse_path", decisions.by_parse_path, decisions.total))
    lines.extend(_counter_lines("by action", decisions.by_action_type, decisions.total))
    lines.extend(_counter_lines("by trigger", decisions.by_trigger))

    goals = analysis.goals
    heading("GOALS")
    lines.append(
        f"goal-tagged      {rate(goals.goal_tagged_rate, 1)} "
        f"({goals.decisions_with_goal} tagged / {goals.decisions_without_goal} untagged)"
    )
    lines.append(f"distinct goals   {goals.distinct_goals_decided_for}")
    lines.append(
        f"spawned {goals.spawned} · suppressed {goals.spawns_suppressed} · "
        f"selected {goals.selected} · progress {goals.progress_events}"
    )
    if goals.actions_withheld or goals.artifacts_run or goals.progress_restatements:
        lines.append(
            f"doing vs describing: artifacts run {goals.artifacts_run} · "
            f"steps withheld {goals.actions_withheld} · "
            f"self-citing writes {goals.progress_restatements}"
        )
        lines.extend(_counter_lines("  withheld while using", goals.withheld_by_tool))
    lines.extend(_counter_lines("spawn origin", goals.spawn_origins))
    lines.extend(_counter_lines("status changes", goals.status_changes))

    directives = analysis.directives
    if directives.detected or directives.declined:
        heading("DIRECTIVES (what the operator asked for)")
        lines.append(
            f"detected {directives.detected} · declined {directives.declined} · "
            f"goals spawned {directives.goals_spawned} · "
            f"duplicates suppressed {directives.duplicates_suppressed}"
        )
        lines.extend(_counter_lines("detection path", directives.detection_paths))
        lines.extend(_counter_lines("outcome", directives.outcomes))

    heading("DRIVES (wall-clock)")
    if not analysis.drives:
        lines.append("  no drive samples in this log")
    for drive in analysis.drives:
        spark = sparkline([v for _, v in drive.series])
        above = (
            f" above≥{drive.threshold:.2f} {_duration(drive.seconds_above_threshold)}"
            if drive.seconds_above_threshold is not None else ""
        )
        lines.append(
            f"  {drive.name:<12} {spark}  "
            f"mean {drive.mean:.2f}  min {drive.minimum:.2f}  max {drive.maximum:.2f}  "
            f"end {drive.last:.2f}  crossings {drive.threshold_crossings}{above}"
        )

    mood = analysis.mood
    heading("MOOD (continuous — labels are threshold cuts, not measurements)")
    if not mood.samples:
        lines.append("  no emotional samples in this log")
    else:
        for name, stats in (
            ("valence", mood.valence), ("arousal", mood.arousal),
            ("dominance", mood.dominance),
        ):
            if not stats:
                continue
            lines.append(
                f"  {name:<10} mean {stats['mean']:+.3f}  median {stats['median']:+.3f}  "
                f"sd {stats['stdev']:.3f}  range [{stats['min']:+.2f}, {stats['max']:+.2f}]  "
                f"p10 {stats['p10']:+.2f}  p90 {stats['p90']:+.2f}"
            )
        strongest = sorted(
            mood.discrete_means.items(), key=lambda kv: kv[1], reverse=True,
        )[:4]
        if strongest:
            lines.append(
                "  discrete   "
                + "  ".join(f"{name} {value:.2f}" for name, value in strongest)
            )
        lines.extend(_counter_lines("mood labels", mood.label_counts, mood.samples))

    tools = analysis.tools
    heading("TOOLS")
    lines.append(
        f"uses             {tools.total_uses}"
        + (f"  ({tools.uses_per_hour:.1f}/hour)" if tools.uses_per_hour is not None else "")
    )
    lines.append(
        f"failure rate     {rate(tools.failure_rate, 1)}  "
        f"({tools.failures} failed / {tools.successes} succeeded"
        + (f" / {tools.unknown_outcome} ungraded)" if tools.unknown_outcome else ")")
    )
    for tool, uses in sorted(tools.by_tool.items(), key=lambda kv: kv[1], reverse=True):
        failures = tools.failures_by_tool.get(tool, 0)
        lines.append(
            f"  {tool:<16} {uses:>4} uses  {failures:>3} failed  "
            f"({rate(tools.failure_rate_by_tool.get(tool), 0)})"
        )
    if tools.fetch_suppressed:
        lines.append(
            f"fetches suppressed {tools.fetch_suppressed}  "
            f"(dead URLs the entity reached for again)"
        )
        for url, count in sorted(
            tools.fetch_suppressed_by_url.items(), key=lambda kv: kv[1], reverse=True,
        )[:5]:
            lines.append(f"  {url[:60]:<60} {count}")
    if tools.net_requests:
        lines.append(f"outbound requests {tools.net_requests}")
        for host, count in sorted(
            tools.net_requests_by_host.items(), key=lambda kv: kv[1], reverse=True,
        )[:10]:
            lines.append(f"  {host:<32} {count}")

    background = analysis.background
    heading("BACKGROUND MIND")
    lines.append(
        f"cycles {background.cycles} · dreams {background.dreams} · "
        f"consolidations {background.consolidations} · summaries {background.summaries} · "
        f"identity reflections {background.identity_reflections}"
    )
    lines.append(
        f"knowledge graph  +{background.concepts_added} concepts, "
        f"+{background.relations_added} relations"
    )
    lines.append(
        f"episodes compressed {background.episodes_compressed}"
    )
    lines.append(
        f"identity mutations {background.identity_mutations}"
        + (
            f" · rejected {background.identity_rejections}"
            if background.identity_rejections else ""
        )
    )
    lines.extend(_counter_lines("mutations", background.identity_mutations_by_kind))
    lines.extend(_counter_lines("rejected", background.identity_rejections_by_reason))
    if background.trait_drift_total:
        lines.append(
            "  net trait drift  "
            + "  ".join(
                f"{name} {value:+.3f}"
                for name, value in sorted(background.trait_drift_total.items())
            )
        )
    lines.extend(_counter_lines("dream origin", background.dream_origins))
    lines.extend(_counter_lines("consolidation origin", background.consolidation_origins))
    lines.extend(_counter_lines("phase failures", background.phase_failures))

    memory = analysis.memory
    if memory.working_merges:
        heading("MEMORY")
        lines.append(
            f"working-memory merges {memory.working_merges}  "
            f"(repeats absorbed instead of re-injected; "
            f"most-repeated item seen {memory.working_max_repeats}×)"
        )
        lines.extend(_counter_lines("merged by type", memory.working_merges_by_type))

    continuity = analysis.continuity
    heading("CONTINUITY")
    lines.append(
        f"boots {continuity.boots} ({continuity.resumed_boots} resumed from a snapshot)"
        + (
            f" · {continuity.log_opens} process(es) wrote these logs"
            if continuity.log_opens else ""
        )
    )
    lines.append(
        f"snapshots {continuity.snapshots} "
        f"({continuity.snapshot_failures} failed) · "
        f"restores {continuity.restores} ({continuity.restore_failures} failed)"
    )
    lines.extend(_counter_lines("snapshot reason", continuity.snapshots_by_reason))
    lines.extend(_counter_lines("fresh start", continuity.fresh_starts_by_reason))

    safety = analysis.safety
    heading("SAFETY & ENDPOINTS")
    lines.append(
        f"rate-limit events {safety.rate_limit_events} · "
        f"kill-file events {safety.kill_file_events}"
    )
    lines.extend(_counter_lines("suppressed", safety.suppressed_tools))
    lines.extend(_counter_lines("kill file", safety.kill_file_phases))
    lines.append(
        f"llm health ok {safety.llm_health_ok} / failed {safety.llm_health_failed} · "
        f"prewarm ok {safety.llm_prewarm_ok} / failed {safety.llm_prewarm_failed}"
    )

    if analysis.warnings:
        heading("WARNINGS")
        for warning in analysis.warnings[:20]:
            lines.append(f"  ! {warning}")
        if len(analysis.warnings) > 20:
            lines.append(f"  ! ... and {len(analysis.warnings) - 20} more")

    lines.append("")
    return "\n".join(lines)


def _counter_lines(
    label: str, counter: dict[str, int], total: int | None = None,
) -> list[str]:
    """Render a counter as indented `label  key  n (pct)` lines."""
    if not counter:
        return []
    lines = [f"  {label}:"]
    for key, count in sorted(counter.items(), key=lambda kv: kv[1], reverse=True):
        share = f"  ({count / total * 100:.1f}%)" if total else ""
        lines.append(f"    {key:<28} {count:>5}{share}")
    return lines


def _iso(timestamp: float | None) -> str:
    """Format a unix timestamp as UTC ISO-8601, or `unknown`."""
    if timestamp is None:
        return "unknown"
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")


def _duration(seconds: float | None) -> str:
    """Human-readable duration, always with the raw seconds alongside."""
    if seconds is None:
        return "unknown"
    if seconds < 90:
        return f"{seconds:.1f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f}m ({seconds:.0f}s)"
    return f"{seconds / 3600:.2f}h ({seconds:.0f}s)"
