"""Self-state persistence — the entity survives its own restarts.

Before this module existed, nothing but the episode database outlived a
process: drives, emotions, identity and working memory were all rebuilt from
config on every boot. The entity woke up every morning as the same stranger.

A `SelfStateSnapshot` is the whole mutable self in one document: drive values
and their satisfaction timestamps, the full PAD emotional state, the complete
identity self-model (including relationships), working memory items, the tick
counter, the loop's behavioural bookkeeping, and goal references (a
forward-compatible placeholder that Phase 2 fills in).

Two ownership rules govern what a restore actually writes back, and they are
the only subtle thing here:

- **Entity-owned state is restored.** Drive *values*, emotions, identity
  traits/interests/values/narrative/relationships, working memory. These are
  mutated by living, so losing them is losing continuity.
- **Operator-owned tuning stays with config.** Drive decay rates, thresholds,
  satisfaction rates, weights, emotional baselines and the entity name come
  from `config.yaml` on every boot. Tuning parameters are recorded in the
  snapshot for forensics but are never applied, so editing `config.yaml` and
  restarting does what an operator expects instead of being silently
  overridden by a stale snapshot.

Writes are atomic: serialize, write a temp file, fsync, `os.replace`. A reader
therefore sees either the previous snapshot or the new one, never a torn file
— which is the point, since the failure mode this defends against is `kill -9`
mid-write.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from prometheus.core.drives import DRIVE_HARD_CAP, DriveSystem
from prometheus.core.emotions import EmotionalState, EmotionSystem
from prometheus.core.decision import ArgDowngrade
from prometheus.core.identity import Identity, Relationship
from prometheus.core.safety import WithheldAction
from prometheus.memory.working import WorkingMemory, WorkingMemoryItem

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
"""Snapshot schema version. Bump when the on-disk shape changes and add a
migration step to `_migrate`."""

RISKY_TOOLS: frozenset[str] = frozenset({
    "shell", "execute_code", "write_file", "api_call",
})
"""Tools that can hang, crash the process, or change the world. A snapshot is
taken immediately before these run, so a hard kill during one loses at most
the action itself rather than the session."""


class SelfStateError(Exception):
    """Raised when a snapshot cannot be read, parsed, or migrated."""


# ── Snapshot schema ──────────────────────────────────────────────────────────


class DriveSnapshot(BaseModel):
    """One drive's persisted state.

    `value`, `last_satisfied` and `last_updated` are entity-owned and restored.
    The tuning parameters below are recorded for forensics (so a snapshot
    explains the behaviour it was taken during) but are NOT applied on restore.
    """

    name: str
    value: float
    last_updated: float = 0.0
    last_satisfied: float = 0.0

    # Recorded for audit only — config.yaml owns these on every boot.
    decay_rate: float = 0.0
    threshold: float = 0.0
    satisfaction_rate: float = 0.0
    weight: float = 0.0


class IdentitySnapshot(BaseModel):
    """The full identity self-model, including relationships."""

    name: str = ""
    openness: float = 0.5
    conscientiousness: float = 0.5
    extraversion: float = 0.5
    agreeableness: float = 0.5
    neuroticism: float = 0.5
    values: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    opinions: dict[str, str] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    self_narrative: str = ""
    relationships: dict[str, Relationship] = Field(default_factory=dict)


class ThoughtSnapshot(BaseModel):
    """The internal monologue in flight when the snapshot was taken.

    Restoring it is what lets the monologue feed forward across a restart
    instead of the entity waking mid-sentence with nothing in its head.
    """

    content: str = ""
    thought_type: str = "reflection"
    triggered_by: str = ""
    timestamp: float = 0.0
    tool_intent: str | None = None


class ConversationTurn(BaseModel):
    """One turn of the rolling chat transcript.

    `role` is normalized to `user` / `assistant` at append time so the prompt
    builder never has to guess which side of the conversation a turn came from.
    """

    role: str = "user"
    content: str = ""
    timestamp: float = 0.0
    tick: int = 0


class LoopSnapshot(BaseModel):
    """The consciousness loop's behavioural bookkeeping.

    This is the operational scar tissue — circuit-breaker counters, message
    cooldown, failed- and repeated-command memory, session novelty tracking.
    Dropping it on restart would mean the entity re-runs commands it already
    knows fail and re-earns novelty bonuses it already spent.
    """

    ticks_since_action: int = 0
    consecutive_thoughts: int = 0
    consecutive_messages: int = 0
    pending_tool_intent: str | None = None
    last_action_result: str | None = None
    last_tool_name: str | None = None
    """What produced `last_action_result` — the tool that ran, or the action
    type ("rest" / "message") when none did. The pair is what the decision
    prompt's "WHAT JUST HAPPENED" block is built from, and a half-restored
    pair silently erases the block: the result would come back with no tool
    to attribute it to, and the entity would wake up unable to see the
    outcome it was in the middle of reacting to. Absent in Phase-1..6
    snapshots, which restore with no attribution — and therefore no block —
    exactly as they did before this field existed."""

    last_arg_downgrade: ArgDowngrade | None = None
    """The tool call the decision engine refused for unusable arguments, and
    which the entity has not been told about yet. Persisted for the same reason
    `last_tool_name` is: a correction the entity was owed on its next decision
    is lost by a restart in between, and the entity then repeats the call it
    was never told had failed. Absent in Phase-1..B snapshots."""

    last_withheld_action: WithheldAction | None = None
    """The action the rate limiter refused on the last decision. A restart
    mid-brake would otherwise hand the entity back a spent budget with no
    record of why it stopped acting — which is the misreading (`F4`) that made
    a containment rail look like a personality trait. Absent in Phase-1..B
    snapshots."""

    current_thought: ThoughtSnapshot | None = None
    used_actions: list[str] = Field(default_factory=list)
    tools_used_this_session: list[str] = Field(default_factory=list)
    failed_commands: list[tuple[str, str, int]] = Field(default_factory=list)
    recent_commands: list[tuple[str, str, int]] = Field(default_factory=list)
    action_rate_window: list[tuple[float, str]] = Field(default_factory=list)
    """`(timestamp, tool)` for every meaningful action still inside the rate
    limiter's rolling window. Persisted because a safety budget that resets on
    restart is not a budget — the scenario the limiter exists for is a runaway
    entity, which is the scenario where something is restarting the process.
    Timestamps are absolute, so entries that aged out while the entity was down
    are simply dropped on restore. Absent in Phase-1..4 snapshots, which
    restore as an empty (full-budget) window."""

    conversation: list[ConversationTurn] = Field(default_factory=list)
    """The rolling chat transcript — what was said to the entity and what it
    said back, trimmed to `consciousness.chat_history_turns`. Persisted for the
    same reason the in-flight thought is: a conversation the entity cannot
    remember across a restart is not continuity, it is a stateless chatbot
    wearing one. Absent in Phase-1..5 snapshots, which restore with no
    transcript."""


class GoalRefsSnapshot(BaseModel):
    """Goal references — the snapshot's link into the SQLite goal store.

    Goal *records* live in their own store (`prometheus/core/goals.py`); the
    self-state snapshot carries only references plus the spawn-cooldown
    bookkeeping, so the previously active goal shapes the very first tick
    after a restart. `extra="allow"` means a snapshot written by a later,
    richer goal layer round-trips through this code intact instead of
    silently dropping fields.
    """

    model_config = ConfigDict(extra="allow")

    active_goal_id: str | None = None
    goal_ids: list[str] = Field(default_factory=list)
    last_spawn_tick: int = 0


class SelfStateSnapshot(BaseModel):
    """A complete, restorable snapshot of the entity's mutable self."""

    schema_version: int = SCHEMA_VERSION
    saved_at: float = Field(default_factory=time.time)
    entity_name: str = ""
    reason: str = "manual"
    """Provenance: why this snapshot was taken (interval / shutdown /
    risky_op / manual). Analogous to a decision's `parse_path`."""

    tick_number: int = 0
    drives: list[DriveSnapshot] = Field(default_factory=list)
    emotions: EmotionalState = Field(default_factory=EmotionalState)
    identity: IdentitySnapshot = Field(default_factory=IdentitySnapshot)
    working_memory: list[WorkingMemoryItem] = Field(default_factory=list)
    loop: LoopSnapshot = Field(default_factory=LoopSnapshot)
    goals: GoalRefsSnapshot = Field(default_factory=GoalRefsSnapshot)

    @property
    def age_seconds(self) -> float:
        """How long ago this snapshot was written — the entity's time asleep."""
        return max(0.0, time.time() - self.saved_at)


class RestoreReport(BaseModel):
    """What a restore actually put back. Logged as the restore audit trail."""

    schema_version: int = SCHEMA_VERSION
    tick_number: int = 0
    saved_at: float = 0.0
    age_seconds: float = 0.0
    drives_restored: list[str] = Field(default_factory=list)
    drives_unknown: list[str] = Field(default_factory=list)
    drives_missing: list[str] = Field(default_factory=list)
    emotions_restored: bool = False
    identity_restored: bool = False
    relationships_restored: int = 0
    working_memory_items: int = 0
    goal_ids: int = 0
    name_conflict: str | None = None
    """Set when `config.identity.name` differs from the snapshot's name. The
    config name wins (the entity has no way to rename itself), but the
    mismatch is surfaced rather than swallowed."""


# ── Store ────────────────────────────────────────────────────────────────────


class SelfStateStore:
    """Atomic read/write of the self-state snapshot file."""

    def __init__(self, path: str | Path = "data/self_state.json") -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        """Path of the snapshot file."""
        return self._path

    def exists(self) -> bool:
        """Whether a snapshot file is present."""
        return self._path.is_file()

    def save(self, snapshot: SelfStateSnapshot) -> int:
        """Write a snapshot atomically.

        Serializes to a sibling temp file, fsyncs it, then `os.replace`s it
        over the target. A concurrent or post-crash reader sees either the old
        snapshot or the new one — never a partial write.

        Args:
            snapshot: The snapshot to persist.

        Returns:
            Number of bytes written.

        Raises:
            OSError: If the snapshot could not be written.
        """
        payload = snapshot.model_dump_json(indent=2) + "\n"
        encoded = payload.encode("utf-8")

        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f"{self._path.name}.tmp-{os.getpid()}")

        try:
            with open(tmp_path, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        self._fsync_dir()
        return len(encoded)

    def load(self) -> SelfStateSnapshot:
        """Read and validate the snapshot file.

        Returns:
            The parsed snapshot.

        Raises:
            SelfStateError: If the file is missing, unreadable, not valid JSON,
                fails validation, or was written by a newer schema version.
        """
        if not self.exists():
            raise SelfStateError(f"No self-state snapshot at {self._path}")

        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SelfStateError(f"Unreadable self-state snapshot {self._path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise SelfStateError(
                f"Self-state snapshot {self._path} is not a JSON object",
            )

        raw = _migrate(raw, path=self._path)

        try:
            return SelfStateSnapshot.model_validate(raw)
        except Exception as exc:  # pydantic ValidationError and friends
            raise SelfStateError(f"Invalid self-state snapshot {self._path}: {exc}") from exc

    def quarantine(self, label: str = "corrupt") -> Path | None:
        """Move the snapshot file aside instead of deleting it.

        Used when a snapshot cannot be loaded (keep it for forensics) and when
        `fresh_start` deliberately discards a good one (keep it for recovery).

        Args:
            label: Suffix label, e.g. "corrupt" or "superseded".

        Returns:
            The new path, or None if there was nothing to move.
        """
        if not self.exists():
            return None
        target = self._path.with_name(f"{self._path.name}.{label}-{int(time.time())}")
        try:
            os.replace(self._path, target)
        except OSError:
            logger.exception("[self_state] failed to quarantine %s", self._path)
            return None
        return target

    def _fsync_dir(self) -> None:
        """Flush the directory entry so the rename itself is durable."""
        try:
            dir_fd = os.open(str(self._path.parent), os.O_RDONLY)
        except OSError:
            return  # Not supported on this platform (e.g. Windows)
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)


def _migrate(raw: dict[str, Any], path: Path) -> dict[str, Any]:
    """Bring a raw snapshot dict up to the current schema version.

    Version 1 is the original schema, so there is nothing to migrate yet; this
    exists so that the first schema change has an obvious home and so that a
    snapshot from a *newer* build is refused loudly instead of being partially
    parsed into a plausible-looking self.
    """
    version = raw.get("schema_version")
    if not isinstance(version, int):
        raise SelfStateError(
            f"Self-state snapshot {path} has no usable schema_version",
        )
    if version > SCHEMA_VERSION:
        raise SelfStateError(
            f"Self-state snapshot {path} has schema_version {version}, "
            f"newer than this build understands ({SCHEMA_VERSION})",
        )
    # Future: chain per-version migrations here, e.g.
    #   if version < 2: raw = _migrate_v1_to_v2(raw)
    return raw


# ── Capture / restore ────────────────────────────────────────────────────────


def capture_self_state(
    *,
    drives: DriveSystem,
    emotions: EmotionSystem,
    identity: Identity,
    working_memory: WorkingMemory,
    tick_number: int,
    loop: LoopSnapshot | None = None,
    goals: GoalRefsSnapshot | None = None,
    reason: str = "manual",
) -> SelfStateSnapshot:
    """Build a snapshot from the live cognitive subsystems.

    Args:
        drives: The live drive system.
        emotions: The live emotion system.
        identity: The live identity/self-model.
        working_memory: The live working memory.
        tick_number: Current consciousness tick counter.
        loop: Loop bookkeeping to persist alongside the cognitive state.
        goals: Goal references (Phase 2 onward).
        reason: Provenance for why this snapshot was taken.

    Returns:
        A fully populated, serializable snapshot.
    """
    drive_snaps = [
        DriveSnapshot(
            name=name,
            value=drive.value,
            last_updated=drive.last_updated,
            last_satisfied=drive.last_satisfied,
            decay_rate=drive.decay_rate,
            threshold=drive.threshold,
            satisfaction_rate=drive.satisfaction_rate,
            weight=drive.weight,
        )
        for name, drive in drives.drives.items()
    ]

    identity_snap = IdentitySnapshot(
        name=identity.name,
        openness=identity.openness,
        conscientiousness=identity.conscientiousness,
        extraversion=identity.extraversion,
        agreeableness=identity.agreeableness,
        neuroticism=identity.neuroticism,
        values=list(identity.values),
        interests=list(identity.interests),
        opinions=dict(identity.opinions),
        preferences=dict(identity.preferences),
        self_narrative=identity.self_narrative,
        relationships={
            eid: rel.model_copy(deep=True)
            for eid, rel in identity.relationships.items()
        },
    )

    return SelfStateSnapshot(
        schema_version=SCHEMA_VERSION,
        saved_at=time.time(),
        entity_name=identity.name,
        reason=reason,
        tick_number=tick_number,
        drives=drive_snaps,
        emotions=emotions.get_state().model_copy(deep=True),
        identity=identity_snap,
        working_memory=working_memory.snapshot_items(),
        loop=loop.model_copy(deep=True) if loop else LoopSnapshot(),
        goals=goals.model_copy(deep=True) if goals else GoalRefsSnapshot(),
    )


def restore_self_state(
    snapshot: SelfStateSnapshot,
    *,
    drives: DriveSystem,
    emotions: EmotionSystem,
    identity: Identity,
    working_memory: WorkingMemory,
) -> RestoreReport:
    """Write a snapshot back into the live cognitive subsystems.

    Restores entity-owned state only; drive tuning parameters, emotional
    baselines and the entity name stay with `config.yaml` (see module
    docstring). Unknown drives in the snapshot and drives missing from it are
    reported rather than raising, so a config change that adds or removes a
    drive doesn't block a boot.

    Args:
        snapshot: The snapshot to apply.
        drives: Live drive system to write into.
        emotions: Live emotion system to write into.
        identity: Live identity to write into.
        working_memory: Live working memory to write into.

    Returns:
        A `RestoreReport` describing exactly what was applied.
    """
    report = RestoreReport(
        schema_version=snapshot.schema_version,
        tick_number=snapshot.tick_number,
        saved_at=snapshot.saved_at,
        age_seconds=snapshot.age_seconds,
    )

    # Drives: values and satisfaction timestamps only.
    seen: set[str] = set()
    for drive_snap in snapshot.drives:
        drive = drives.drives.get(drive_snap.name)
        if drive is None:
            report.drives_unknown.append(drive_snap.name)
            continue
        drive.value = max(0.0, min(DRIVE_HARD_CAP, drive_snap.value))
        drive.last_satisfied = drive_snap.last_satisfied
        drive.last_updated = drive_snap.last_updated or time.time()
        seen.add(drive_snap.name)
        report.drives_restored.append(drive_snap.name)
    report.drives_missing = [name for name in drives.drives if name not in seen]

    # Emotions: the whole PAD + discrete state. Baselines stay from config.
    emotions.state = snapshot.emotions.model_copy(deep=True)
    report.emotions_restored = True

    # Identity: everything the entity can change about itself.
    ident = snapshot.identity
    if ident.name and ident.name != identity.name:
        report.name_conflict = ident.name
    identity.openness = ident.openness
    identity.conscientiousness = ident.conscientiousness
    identity.extraversion = ident.extraversion
    identity.agreeableness = ident.agreeableness
    identity.neuroticism = ident.neuroticism
    identity.values = list(ident.values)
    identity.interests = list(ident.interests)
    identity.opinions = dict(ident.opinions)
    identity.preferences = dict(ident.preferences)
    if ident.self_narrative:
        identity.self_narrative = ident.self_narrative
    identity.relationships = {
        eid: rel.model_copy(deep=True) for eid, rel in ident.relationships.items()
    }
    report.identity_restored = True
    report.relationships_restored = len(identity.relationships)

    # Working memory.
    report.working_memory_items = working_memory.restore(snapshot.working_memory)

    report.goal_ids = len(snapshot.goals.goal_ids)
    return report


def summarize_drives(items: Iterable[DriveSnapshot]) -> str:
    """Render drive values as a greppable `name=value` string for INFO lines."""
    return " ".join(f"{d.name}={d.value:.2f}" for d in items)
