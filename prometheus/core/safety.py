"""Safety rails — the in-repo half of containment.

Most of this entity's containment is host-level and lives outside the repo:
Tailscale ACLs restricting the LXC to two vLLM ports, the SSH forced-command
wrapper, nightly Proxmox snapshots, off-box log shipping, a cron watchdog
(see `docs/OPERATIONS.md`). This module is the half that has to live inside
the process, because the host cannot see a decision before it becomes an
action:

- `ActionRateLimiter` caps *meaningful* tool actions in a rolling window. On
  breach the loop substitutes a forced REST for the action it was about to
  take: the entity keeps perceiving, thinking and remembering — it just stops
  touching the world until the window clears. A runaway loop is then bounded
  in actions/hour rather than in ticks/hour, which is the quantity that
  actually costs anything (shell commands, files written, pages fetched).
- `KillFile` is the manual brake. `touch data/STOP` and the entity snapshots
  its self-state and halts cleanly at the top of the next tick. It is a file
  rather than an API call on purpose: a watchdog that has to authenticate to
  a wedged process is a watchdog that fails exactly when it is needed, and a
  file survives an unresponsive event loop, a full request queue, and a
  restart.

Neither rail may raise into the loop. Both are observable the way the
decision engine is: a provenance value (`rate_limited_rest` on the
substituted decision), greppable `[safety]` INFO/WARNING lines, and distinct
`safety.*` JSONL events.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

logger = logging.getLogger(__name__)

RATE_LIMITED_REST_PATH = "rate_limited_rest"
"""Decision provenance for an action the limiter refused.

Deliberately unchanged: a run's braked fraction is computed from exactly this
string by `prometheus analyze`, by the watchdog in `docs/OPERATIONS.md`, and by
the archived logs the observation papers are written from. It is a constant
rather than a literal only so the substitution and the code that reads the
substitution back (the appraisal, the feedback record) cannot drift apart."""

MEANINGFUL_TOOLS: frozenset[str] = frozenset({
    "shell", "web_search", "web_fetch", "write_file", "execute_code", "read_file",
})
"""Tools that count as the entity *doing something* rather than deliberating.

This is the set the circuit breaker has always used to decide whether a tick
counted as action; the rate limiter reuses it deliberately rather than
introducing a third overlapping definition of "real action" beside it and
`RISKY_TOOLS` (docs/DECISIONS.md, Phase 1). `journal` and `api_call` are
absent for the same reason the breaker excluded them: journalling is the
entity talking to itself, and `api_call` is not registered as a meaningful
action anywhere else in the loop. Both still appear in the outbound audit and
in `RISKY_TOOLS` where they belong."""

KILL_FILE_NOTE_CHARS = 500
"""How much of the kill file's content is carried into the log event. A
watchdog writes *why* it stopped the entity into the file; that reason is the
most important field in the halt event."""


class WithheldAction(BaseModel):
    """What the limiter refused, in the entity's own terms.

    A breach substitutes a forced REST for the action the entity chose. From
    the inside that was indistinguishable from choosing to rest, so the entity
    invented reasons for its own quietness and identity reflection then wrote
    those inventions down as interests. This record is the honest version: the
    action that was withheld, whose decision it was, and when the entity may
    act again. It travels into the next tick's perception summary and decision
    prompt, and it is what tells the outcome appraisal that this rest was not
    chosen.
    """

    tool_name: str
    """The meaningful tool the entity picked and did not get to run."""
    tick_number: int = 0
    seconds_until_slot: float = 0.0
    actions_in_window: int = 0
    max_actions: int = 0
    window_seconds: float = 0.0

    # Every field above is read by `explain()`. The refused decision's parse
    # path and goal are deliberately absent: `safety.rate_limited` already
    # records both at the same instant, and a second copy nothing reads is the
    # write-without-a-read-path this codebase was built to stop repeating.

    def explain(self) -> str:
        """One honest paragraph, for the perception summary and the prompt.

        Deliberately free of "error" and "failed": the loop grades an outcome
        as a failure by looking for those words, and a rate limit is neither.
        Nothing went wrong, nothing of the entity's was refused on its merits,
        and the goal it was serving must not be blamed for the operator's cap.
        """
        return (
            f"Your chosen action ({self.tool_name}) at tick {self.tick_number} "
            f"was NOT performed. The operator's action rate limit is spent — "
            f"{self.actions_in_window}/{self.max_actions} actions in the last "
            f"{self.window_seconds:.0f}s — so it was replaced with rest. You "
            f"did not choose to rest, and nothing went wrong: this is a cap on "
            f"how often you may act on the world, not a judgement of what you "
            f"chose. The next action slot frees in "
            f"{self.seconds_until_slot:.0f}s."
        )


class ActionRateLimiter:
    """Rolling-window cap on meaningful tool actions.

    Holds the timestamp of every meaningful action inside `window_seconds` and
    refuses a new one once `max_actions` already occupy the window. The window
    rolls: 60/hour means "60 actions never fit inside any one hour", not "60
    per clock hour" — a fixed bucket would happily pass 120 actions across a
    boundary, which is the exact burst the rail exists to stop.

    The limiter records actions even when disabled, so the counters the API and
    the event log report stay truthful about what the entity actually did; only
    the *check* is gated on `enabled`.
    """

    def __init__(
        self,
        max_actions: int = 60,
        window_seconds: float = 3600.0,
        enabled: bool = True,
    ) -> None:
        self._max_actions = max(0, int(max_actions))
        self._window = max(0.0, float(window_seconds))
        self._enabled = bool(enabled)
        self._actions: deque[tuple[float, str]] = deque()
        self._breaches: int = 0
        self._total_recorded: int = 0

    # ── Configuration ────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        """Whether breaches are enforced (recording happens either way)."""
        return self._enabled

    @property
    def max_actions(self) -> int:
        """Ceiling on meaningful actions inside the window."""
        return self._max_actions

    @property
    def window_seconds(self) -> float:
        """Length of the rolling window."""
        return self._window

    @property
    def breaches(self) -> int:
        """How many actions this run has been refused."""
        return self._breaches

    @property
    def total_recorded(self) -> int:
        """How many meaningful actions have been recorded, ever (this self)."""
        return self._total_recorded

    # ── Window mechanics ─────────────────────────────────────────────────

    def _prune(self, now: float) -> None:
        """Drop actions that have aged out of the window."""
        cutoff = now - self._window
        while self._actions and self._actions[0][0] <= cutoff:
            self._actions.popleft()

    def count(self, now: float | None = None) -> int:
        """Meaningful actions currently inside the window."""
        now = time.time() if now is None else now
        self._prune(now)
        return len(self._actions)

    def would_breach(self, now: float | None = None) -> bool:
        """Whether one more meaningful action would exceed the cap."""
        if not self._enabled:
            return False
        now = time.time() if now is None else now
        self._prune(now)
        return len(self._actions) >= self._max_actions

    def record(self, tool: str, now: float | None = None) -> None:
        """Charge one meaningful action to the window."""
        now = time.time() if now is None else now
        self._prune(now)
        self._actions.append((now, tool))
        self._total_recorded += 1
        logger.debug(
            "[safety] rate_limit recorded tool=%s actions=%d/%d window=%.0fs",
            tool, len(self._actions), self._max_actions, self._window,
        )

    def note_breach(self) -> int:
        """Count one refused action. Returns the run's breach total."""
        self._breaches += 1
        return self._breaches

    def seconds_until_slot(self, now: float | None = None) -> float:
        """Seconds until the oldest action ages out and a slot frees up.

        0.0 when the budget is not spent. With `max_actions` at 0 there is no
        slot to wait for, so this reports the full window rather than a time
        that will never arrive.
        """
        now = time.time() if now is None else now
        self._prune(now)
        if not self._enabled or len(self._actions) < self._max_actions:
            return 0.0
        if self._max_actions <= 0 or not self._actions:
            return self._window
        # The oldest action inside the window is the one whose expiry frees a
        # slot; with a full window that is exactly the head of the deque.
        oldest = self._actions[len(self._actions) - self._max_actions][0]
        return max(0.0, oldest + self._window - now)

    # ── Persistence ──────────────────────────────────────────────────────

    def export(self) -> list[tuple[float, str]]:
        """The window's contents, for the self-state snapshot.

        A safety budget that resets on restart is not a safety budget: the
        failure mode this rail guards against (a runaway entity) is exactly the
        one where a supervisor is restarting the process.
        """
        self._prune(time.time())
        return list(self._actions)

    def load(self, actions: Iterable[Iterable[Any]]) -> int:
        """Restore a window from a snapshot. Stale entries are dropped.

        Timestamps are absolute wall-clock, so an entity that was down for
        longer than the window comes back with a full budget — correct, since
        those actions really are outside the window now.

        Returns:
            How many actions were restored into the window.
        """
        now = time.time()
        restored: list[tuple[float, str]] = []
        for entry in actions or []:
            try:
                timestamp, tool = tuple(entry)[:2]
                timestamp = float(timestamp)
            except (TypeError, ValueError):
                continue
            if timestamp > now - self._window:
                restored.append((timestamp, str(tool)))
        restored.sort(key=lambda item: item[0])
        self._actions = deque(restored)
        return len(restored)

    # ── Observability ────────────────────────────────────────────────────

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        """Current state, for `/api/safety` and for event payloads."""
        now = time.time() if now is None else now
        count = self.count(now)
        return {
            "enabled": self._enabled,
            "actions_in_window": count,
            "max_actions": self._max_actions,
            "window_seconds": self._window,
            "remaining": max(0, self._max_actions - count) if self._enabled else None,
            "seconds_until_slot": self.seconds_until_slot(now),
            "breaches": self._breaches,
            "total_recorded": self._total_recorded,
            "tools": sorted(MEANINGFUL_TOOLS),
        }


class KillFile:
    """The manual brake: a file whose existence halts cognition.

    `touch data/STOP` — by an operator or by the host watchdog — stops the
    entity at the top of its next tick, after a self-state snapshot. Anything
    written into the file is carried into the halt event, so a watchdog can
    record why it pulled the brake.

    Checking is deliberately forgiving in one direction only: a file that
    exists but cannot be read still halts the entity. The rail must fail
    closed, because the case where the brake is unreadable is not the case in
    which to keep acting.
    """

    def __init__(self, path: str | Path = "data/STOP", enabled: bool = True) -> None:
        self._path = Path(path)
        self._enabled = bool(enabled)

    @property
    def path(self) -> Path:
        """Where the brake lives."""
        return self._path

    @property
    def enabled(self) -> bool:
        """Whether the kill file is honoured at all."""
        return self._enabled

    def exists(self) -> bool:
        """Whether the brake is currently pulled. Never raises."""
        if not self._enabled:
            return False
        try:
            return self._path.exists()
        except OSError:
            return False

    def read(self) -> dict[str, Any] | None:
        """Describe the brake, or None when it is not pulled. Never raises.

        Returns:
            `{path, note, created_at, age_seconds, readable}` or None.
        """
        if not self.exists():
            return None

        note = ""
        created_at = 0.0
        readable = True
        try:
            created_at = self._path.stat().st_mtime
            note = self._path.read_text(encoding="utf-8", errors="replace")
            note = note.strip()[:KILL_FILE_NOTE_CHARS]
        except FileNotFoundError:
            # Raced with a removal between exists() and read(): the brake is
            # off after all.
            return None
        except OSError as exc:
            readable = False
            note = f"(unreadable: {type(exc).__name__})"

        return {
            "path": str(self._path),
            "note": note,
            "created_at": created_at,
            "age_seconds": max(0.0, time.time() - created_at) if created_at else 0.0,
            "readable": readable,
        }

    def summary(self) -> dict[str, Any]:
        """Current state, for `/api/safety`."""
        stamp = self.read()
        return {
            "enabled": self._enabled,
            "path": str(self._path),
            "present": stamp is not None,
            "note": stamp["note"] if stamp else "",
            "age_seconds": stamp["age_seconds"] if stamp else 0.0,
        }
