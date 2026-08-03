"""Structured ML-ready event logging in JSONL format.

Captures every significant cognitive event for future ML training:
drive threshold crossings, decisions, tool usage, outcomes.

One log file per boot. `logs/events.jsonl` is the *configured* path; with
rotation on (the default in `config.yaml`) each boot derives its own file from
it — `logs/events-20260803T053300Z.jsonl` — so a night of eight restarts leaves
eight files instead of one that silently contains eight runs. The stamp is UTC
and fixed-width, so a directory listing sorts chronologically, and
`prometheus analyze` takes several files or a glob and merges them back into
one run report (`prometheus/analysis.py`).
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# UTC, fixed width, no separators: `events-20260803T053300Z.jsonl`. Lexical
# order is chronological order, which is what makes `logs/events*.jsonl` a
# usable default for the analyzer and `ls` a usable index for an operator.
BOOT_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"

# How many same-second boots get their own file before we give up and append.
# A restart loop under `Restart=on-failure` can boot twice inside one second,
# and two boots sharing a file is the exact conflation rotation exists to end.
_MAX_SAME_SECOND_BOOTS = 100


def boot_stamp(boot_time: float | None = None) -> str:
    """Format a boot time as the stamp that names its log file."""
    moment = (
        datetime.fromtimestamp(boot_time, tz=timezone.utc)
        if boot_time is not None
        else datetime.now(timezone.utc)
    )
    return moment.strftime(BOOT_STAMP_FORMAT)


def boot_log_path(base_path: str | Path, boot_time: float | None = None) -> Path:
    """Derive this boot's own log file from the configured log path.

    `logs/events.jsonl` becomes `logs/events-<stamp>.jsonl`. If that name is
    already taken — two boots inside the same second — a `-2`, `-3`, ... suffix
    is appended rather than sharing the file, because the whole point of
    rotation is that one file is one boot.

    Args:
        base_path: The configured `logging.event_log_path`.
        boot_time: Unix timestamp of this boot; now when omitted.

    Returns:
        The path this boot should write to. Not created here.
    """
    base = Path(base_path)
    stamp = boot_stamp(boot_time)
    candidate = base.with_name(f"{base.stem}-{stamp}{base.suffix}")
    if not candidate.exists():
        return candidate
    for attempt in range(2, _MAX_SAME_SECOND_BOOTS + 1):
        candidate = base.with_name(f"{base.stem}-{stamp}-{attempt}{base.suffix}")
        if not candidate.exists():
            return candidate
    # Pathological: a hundred boots in one second. Appending is worse than a
    # fresh file and better than failing to log at all.
    return base.with_name(f"{base.stem}-{stamp}{base.suffix}")


class CognitiveEvent(BaseModel):
    """A single logged cognitive event."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    event_type: str
    entity_id: str = "default"
    data: dict[str, Any] = Field(default_factory=dict)
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    trigger: str | None = None
    decision: str | None = None
    outcome: str | None = None


class EventLogger:
    """Structured JSONL logger for cognitive events.

    Writes to a JSONL file where each line is a complete JSON object.
    This format is directly consumable by ML training pipelines.
    """

    def __init__(
        self,
        log_path: str = "logs/events.jsonl",
        *,
        rotate_per_boot: bool = False,
        boot_time: float | None = None,
    ) -> None:
        """Open (lazily) the log this process will write.

        Args:
            log_path: The configured path. Written to verbatim unless rotating.
            rotate_per_boot: Write `<stem>-<boot stamp><suffix>` beside it
                instead, so one file is one boot. Off by default so a direct
                construction writes exactly where it was told; `PrometheusApp`
                passes `logging.rotate_per_boot`, which is on.
            boot_time: Unix timestamp naming this boot; now when omitted.
        """
        self._base_path = Path(log_path)
        self._rotate_per_boot = bool(rotate_per_boot)
        self._log_path = (
            boot_log_path(self._base_path, boot_time)
            if self._rotate_per_boot else self._base_path
        )
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._rotate_per_boot:
            # Claim the name now: it settles the same-second race, and it means
            # the file an operator (and the watchdog's heartbeat) is looking for
            # exists from boot rather than from the first event.
            self._log_path.touch(exist_ok=True)
        self._file = None

    @property
    def path(self) -> Path:
        """The file this process is actually writing."""
        return self._log_path

    @property
    def base_path(self) -> Path:
        """The configured path rotation was derived from."""
        return self._base_path

    @property
    def rotate_per_boot(self) -> bool:
        """Whether this logger derived its own per-boot file."""
        return self._rotate_per_boot

    async def log_opened(self, entity_id: str = "default") -> None:
        """Record, in the log itself, that a process started writing it.

        The first line of every boot's file. It carries the provenance of the
        file's own naming (`per_boot_rotation` / `single_file`), so a log says
        how it came to exist — and, in a *non*-rotated log where several boots
        append to one file, how many boots are actually in there. That was
        exactly the thing the operator's `run-003` could not be asked.
        """
        await self.log(
            event_type="log.opened",
            data={
                "reason": (
                    "per_boot_rotation" if self._rotate_per_boot else "single_file"
                ),
                "path": str(self._log_path),
                "base_path": str(self._base_path),
                "rotate_per_boot": self._rotate_per_boot,
                "pid": os.getpid(),
            },
            trigger="boot",
            entity_id=entity_id,
        )

    def _ensure_file(self) -> None:
        """Ensure the log file is open for writing."""
        if self._file is None or self._file.closed:
            self._file = open(self._log_path, "a", encoding="utf-8")

    async def log(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
        state_before: dict[str, Any] | None = None,
        state_after: dict[str, Any] | None = None,
        trigger: str | None = None,
        decision: str | None = None,
        outcome: str | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a cognitive event.

        Args:
            event_type: Type of event (e.g., "drive.threshold_crossed", "decision.made").
            data: Additional event-specific data.
            state_before: Full cognitive state before the event.
            state_after: Full cognitive state after the event.
            trigger: What triggered this event.
            decision: The decision made (if applicable).
            outcome: The result of the action (if applicable).
            entity_id: The entity this event belongs to.
        """
        event = CognitiveEvent(
            event_type=event_type,
            entity_id=entity_id,
            data=data or {},
            state_before=state_before,
            state_after=state_after,
            trigger=trigger,
            decision=decision,
            outcome=outcome,
        )

        try:
            self._ensure_file()
            line = event.model_dump_json() + "\n"
            self._file.write(line)
            self._file.flush()
        except Exception:
            logger.exception(f"Failed to write event log: {event_type}")

    async def log_tick(
        self,
        tick_number: int,
        state: dict[str, Any],
        thought: str | None = None,
        action: str | None = None,
        result: str | None = None,
        trigger: str | None = None,
        decision: dict[str, Any] | None = None,
        parse_path: str | None = None,
        forced: bool | None = None,
        drives: dict[str, float] | None = None,
        goal_id: str | None = None,
        tool_name: str | None = None,
        tool_success: bool | None = None,
    ) -> None:
        """Convenience method for logging a consciousness loop tick.

        Args:
            tick_number: The tick count.
            state: Full cognitive state snapshot.
            thought: Internal monologue for this tick.
            action: Action taken (if any).
            result: Result of action (if any).
            trigger: What triggered the tick (message / drive / idle).
            decision: Full decision record (action, tool, args, reasoning, raw output).
            parse_path: How the decision was produced (structured / fallback / forced / ...).
            forced: Whether the circuit breaker forced this action.
            drives: Current drive levels.
            goal_id: The goal this tick's decision served (None when no goal
                was selectable).
            tool_name: The tool this tick executed, if any.
            tool_success: Whether that tool succeeded. None for ticks that ran
                no tool. Recorded explicitly so tool failure rates are a field
                rather than a guess made by string-matching the result prose
                (`prometheus analyze` falls back to that only for logs written
                before this field existed).
        """
        await self.log(
            event_type="consciousness.tick",
            data={
                "tick_number": tick_number,
                "thought": thought,
                "action": action,
                "result": result,
                "decision": decision,
                "parse_path": parse_path,
                "circuit_breaker_forced": forced,
                "drives": drives,
                "goal_id": goal_id,
                "tool_name": tool_name,
                "tool_success": tool_success,
            },
            state_after=state,
            trigger=trigger,
        )

    async def log_decision_event(
        self,
        subtype: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log something that happened *to* a decision after it was made.

        The tick event records the decision the loop acted on. This records the
        one it did not: an `arg_downgraded` event carries the tool the model
        actually chose and the arguments that failed validation, both of which
        the substituted WAIT throws away. Without it the log shows a tick whose
        `parse_path` ends in `+arg_downgrade_wait` and whose `tool_name` is
        null — the fact that something was refused, with no way to see what.

        Args:
            subtype: E.g. "arg_downgraded".
            reason: Provenance — why the decision was changed (e.g.
                "missing_required_params").
            data: Event-specific payload (the chosen tool, the missing
                parameters, the arguments the model sent).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"decision.{subtype}",
            data={"reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_drive_event(
        self,
        drive_name: str,
        event_subtype: str,
        value: float,
        threshold: float | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a drive-related event.

        Args:
            drive_name: Name of the drive.
            event_subtype: E.g., "threshold_crossed", "satisfied", "updated".
            value: Current drive value.
            threshold: The threshold (if relevant).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"drive.{event_subtype}",
            data={
                "drive": drive_name,
                "value": value,
                "threshold": threshold,
            },
            entity_id=entity_id,
        )

    async def log_self_state_event(
        self,
        subtype: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a self-state persistence event.

        Every snapshot, restore, and failure to do either is an auditable
        event: continuity is a claim the log has to be able to back up.

        Args:
            subtype: E.g. "snapshot", "restored", "restore_failed",
                "snapshot_failed", "fresh_start".
            reason: Provenance — why it happened (interval / shutdown /
                risky_op / manual / no_snapshot / corrupt_snapshot / ...).
            data: Event-specific payload (paths, counts, before/after values).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"self_state.{subtype}",
            data={"reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_goal_event(
        self,
        subtype: str,
        goal_id: str,
        reason: str,
        data: dict[str, Any] | None = None,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a goal mutation or selection event.

        Every goal mutation is a distinct JSONL event type carrying
        before/after values and the reasoning or episode IDs that motivated it
        (Hard Constraint 5 in the build plan).

        Args:
            subtype: E.g. "spawned", "selected", "progress", "status_changed".
            reason: Provenance — what motivated the event (origin, criteria,
                API action, ...).
            goal_id: The goal this event belongs to.
            data: Event-specific payload (selection breakdown, progress entry,
                motivating thought, episode IDs).
            before: Goal summary before the mutation (None for spawns).
            after: Goal summary after the mutation.
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"goal.{subtype}",
            data={"goal_id": goal_id, "reason": reason, **(data or {})},
            state_before=before,
            state_after=after,
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_directive_event(
        self,
        subtype: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log how one user message was classified by the directive channel.

        Distinct from `goal.spawned`, which records the goal a directive
        produced: this records the *classification* — every message the entity
        was told, the verdict, and which tier produced it. Without it, a
        directive that was never recognized is indistinguishable from one that
        was recognized and suppressed as a duplicate, and "why did nothing
        happen when I asked" is exactly the question F1 left unanswerable.

        Args:
            subtype: "detected" (read as an instruction) or "declined" (read as
                conversation).
            reason: Provenance — the detection path that produced the verdict
                (`llm_structured` / `heuristic_fallback` / `disabled`).
            data: The assessment, the message, and what became of it
                (`goal_spawned` / `duplicate_suppressed` / `below_confidence`).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"directive.{subtype}",
            data={"reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_background_event(
        self,
        subtype: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a background-mind event.

        The background mind is failure-isolated from the foreground loop, so
        the JSONL log is the only place its work is visible after the fact.
        Each payload carries both the inputs it worked from (episode IDs, the
        episodes themselves for a summary) and the outputs it produced.

        Args:
            subtype: E.g. "cycle", "dream", "consolidation", "summary",
                "identity_reflection", "phase_failed".
            reason: Provenance — cadence, or how the output was produced
                (llm_composed / concatenation_fallback / llm_extracted /
                frequency_fallback / llm_summarized).
            data: Event-specific payload with `inputs` and `outputs`.
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"background.{subtype}",
            data={"reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_safety_event(
        self,
        subtype: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a safety-rail event.

        The rails are the in-repo half of containment (see
        `docs/OPERATIONS.md`), and a rail that fires without leaving a record
        is indistinguishable from one that never fired. Both rails are loud:
        a refused action and a halt each get their own event carrying what was
        suppressed and the state of the window at the time.

        Args:
            subtype: "rate_limited" (an action was refused and replaced with a
                forced REST) or "kill_file" (the brake was pulled).
            reason: Provenance — "max_actions_per_window" for the limiter,
                "boot" / "tick" for the phase in which the kill file was seen.
            data: Event-specific payload (suppressed tool and args, window
                counters, kill-file note and age).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"safety.{subtype}",
            data={"reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_tool_event(
        self,
        subtype: str,
        tool: str,
        reason: str,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log a tool-layer decision the loop made *instead of* running a tool.

        Distinct from `safety.*`, which is containment (what the operator will
        not let the entity do), and from the tick's own tool record, which is
        what actually ran. This is the entity steering itself: an action it
        chose, refused on the evidence of its own memory, and was told about.
        A suppression with no event is indistinguishable from a tool that
        silently did nothing — the failure mode this whole phase is about.

        Args:
            subtype: E.g. "fetch_suppressed".
            tool: The tool whose call was suppressed.
            reason: Provenance — why (e.g. "url_recently_failed").
            data: Event-specific payload (the args suppressed, the remembered
                failure, how much of the block window is left).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"tool.{subtype}",
            data={"tool": tool, "reason": reason, **(data or {})},
            trigger=reason,
            entity_id=entity_id,
        )

    async def log_net_request(
        self,
        tool: str,
        url: str,
        method: str = "GET",
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log one outbound request, BEFORE it is made.

        Egress is the containment boundary that matters most: the entity's
        reach beyond the LXC is exactly what its tools fetch. Logging the full
        URL before the request means a request that hangs, crashes the process
        or is cut off by the host firewall is still in the record — an audit
        written afterwards would miss precisely the events worth auditing.

        Credentials never travel in these payloads: request headers (which may
        carry API keys) and bodies are deliberately not logged, only the tool,
        the method and the URL it is about to call.

        Args:
            tool: The tool making the request.
            url: The full URL, unredacted — this is the audit's whole point.
            method: HTTP method.
            data: Extra context (search provider, purpose).
            entity_id: The entity ID.
        """
        from urllib.parse import urlparse

        try:
            host = urlparse(url).hostname or ""
        except ValueError:
            host = ""

        await self.log(
            event_type="net_request",
            data={
                "tool": tool,
                "method": method,
                "url": url,
                "host": host,
                **(data or {}),
            },
            trigger=tool,
            entity_id=entity_id,
        )

    async def log_identity_event(
        self,
        subtype: str,
        field: str,
        reason: str,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        episode_ids: list[str] | None = None,
        data: dict[str, Any] | None = None,
        entity_id: str = "default",
    ) -> None:
        """Log one identity mutation.

        Every identity mutation is a distinct JSONL event type carrying
        before/after values and the episode IDs that motivated it (Hard
        Constraint 5 in the build plan). Identity is the slowest-moving,
        least-reversible state the entity has; nothing may change it silently.

        Args:
            subtype: E.g. "interest_added", "value_added", "narrative_updated",
                "trait_drifted", "interaction_recorded".
            field: The self-model field that changed.
            reason: What motivated the mutation.
            before: The field's value before the mutation.
            after: The field's value after the mutation.
            episode_ids: Episodes that motivated it — the audit trail.
            data: Extra payload (reasoning, cycle number, drift amounts).
            entity_id: The entity ID.
        """
        await self.log(
            event_type=f"identity.{subtype}",
            data={
                "field": field,
                "reason": reason,
                "episode_ids": list(episode_ids or []),
                **(data or {}),
            },
            state_before=before,
            state_after=after,
            trigger=reason,
            entity_id=entity_id,
        )

    async def close(self) -> None:
        """Close the log file."""
        if self._file and not self._file.closed:
            self._file.close()
