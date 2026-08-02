# Decisions

Judgment calls made while executing `docs/BUILD_PLAN.md`, one entry per call
with the reasoning that produced it. Entries here are **binding on later
phases** — where they refine or override the build plan's pre-implementation
sketches, these win. Append; never rewrite history.

---

## Phase 1 — Persist the self

### Snapshot format: one atomic JSON document, not SQLite

The plan's architecture section says "SQLite for goal and self-state
persistence", but the Phase 1 body specifies "atomic writes (temp file +
rename)" — a file-level technique that has no meaning inside a SQLite
database. I resolved the conflict in favour of the more specific,
implementation-level instruction and stored the snapshot as a single JSON
document at `data/self_state.json`, written via temp file + fsync +
`os.replace`. The reasoning: self-state is one indivisible document restored
all-or-nothing, which is exactly what whole-file replacement gives you, and
the failure mode being defended against is `kill -9` mid-write, where a torn
file is the whole risk. There is nothing to query — no rows, no indexes, no
partial reads. A JSON document is also directly greppable during an overnight
run, which matters for a project whose observability story is "every subsystem
gets the treatment the decision engine has". **This does not overturn the
SQLite decision for goals.** Phase 2's `Goal` records are a queryable
collection with status filters and timestamps; they should go in SQLite as
planned. Self-state carries only goal *references* (see below), so the two
stores stay cleanly separated.

### Restore boundary: entity-owned state is restored, operator-owned tuning is not

A snapshot records everything, but a restore deliberately writes back only
what the entity itself changes by living: drive *values* and satisfaction
timestamps, the full emotional state, identity traits/interests/values/
opinions/preferences/narrative/relationships, and working memory. Drive tuning
(`decay_rate`, `threshold`, `satisfaction_rate`, `weight`), the emotional
baselines, and `identity.name` are re-read from `config.yaml` on every boot
even though the snapshot contains them. Two reasons. First, the failure mode
of the alternative is nasty and silent: an operator edits a threshold in
`config.yaml`, restarts, and nothing changes because a months-old snapshot is
pinning the old value — with no error to explain it. Second, the entity has no
code path that mutates tuning parameters or its own name, so config-wins never
destroys entity-authored data; it only overrides values that were themselves
copied from config. The tuning in force at snapshot time is still *recorded*
in the file, so a snapshot explains the behaviour it was taken during, and a
name mismatch is surfaced in the restore report and the INFO line rather than
swallowed. Later phases mutating identity (Phase 4's `drift_trait`,
`add_interest`, `add_value`, `update_self_narrative`) land on the
entity-owned side of this line and therefore persist — which is the point.

### Loop bookkeeping is persisted alongside the cognitive state

Phase 1's required list is drives, emotions, identity, working memory, tick
counter and goal references. I also persist the consciousness loop's
behavioural bookkeeping — circuit-breaker counters (`ticks_since_action`,
`consecutive_thoughts`), the message cooldown counter, failed-command and
repeated-command memory, per-session novelty tracking, the pending tool
intent, and the in-flight thought. This is scope beyond the letter of the
phase, so it needs justifying: the build plan names exactly these mechanisms
as "scar tissue from 8 real multi-hour runs" that must never be regressed, and
without them in the snapshot every restart hands the entity back a clean slate
of mistakes — it re-runs commands it already learned fail, re-earns novelty
bonuses it already spent, and resets a circuit breaker that was mid-count.
Restoring the in-flight thought additionally serves signature #1: the
monologue feeds forward across the restart instead of the entity waking
mid-sentence with an empty head. It is additive, costs a few hundred bytes,
and is covered by tests.

### Goal references ride along from Phase 1, with `extra="allow"`

`GoalRefsSnapshot` holds `active_goal_id` and `goal_ids` and is configured to
accept and re-serialize unknown fields. Phase 1 has no goal system, so this
always writes empty — but it means Phase 2 inherits continuity rather than
having to add it, and a snapshot written by a later, richer goal layer
round-trips through this code intact instead of silently losing fields. Phase
2 should keep goal *records* in its own store and put only references here; if
it needs more per-goal state in the snapshot (selection weights, staleness
counters), it can add fields without a schema bump.

### Restore happens inside `start()`, before the clock starts

Restore is the first thing `ConsciousnessLoop.start()` does, before
`_last_tick_time` is set and before the loop task is created. Ordering
matters: if the clock were started first, the first tick's `dt` would measure
the entire time the entity was down, and every drive would jump by hours of
accumulation on the first tick — the restored values would be correct for
about one millisecond. Putting restore in `start()` rather than in a separate
method the caller must remember means any current or future caller gets
continuity for free; it is idempotent, and `restore_self_state()` /
`snapshot_self_state()` remain callable directly for tests and for the API
surface later phases will add.

### A corrupt snapshot is quarantined, never fatal, never deleted

If the snapshot cannot be parsed — bad JSON, failed validation, missing
`schema_version` — the entity logs loudly, emits a `self_state.restore_failed`
event, renames the file to `<name>.corrupt-<timestamp>` and boots clean. A
snapshot from a *newer* schema version is refused the same way rather than
partially parsed into a plausible-looking self. The principle: a bad file must
never be able to stop the entity from waking up, and it must never be silently
destroyed either, because it is the only forensic record of whatever produced
it. `fresh_start: true` uses the same mechanism with a `.superseded-<ts>`
label, so deliberately discarding a good self is also reversible.

### A shutdown before the loop ever ran does not write a snapshot

`stop()` snapshots on the way out, but only if this session actually lived —
if `start()` ran (so a restore was attempted) or at least one tick completed.
The hole this closes: a process that constructs the loop, fails during
startup, and unwinds through `stop()` would otherwise write a snapshot of the
default config-built self straight over a good one, destroying the entity's
history at exactly the moment something is already going wrong. Skipping is
logged, so the absence of a shutdown snapshot is explicable rather than
mysterious.

### "Before risky operations" means the four world-changing tools

The phase says to snapshot before risky operations without defining the set. I
defined `RISKY_TOOLS = {shell, execute_code, write_file, api_call}` in
`core/self_state.py`: the tools that can hang, crash the process, or change
state outside the entity. `web_search`, `web_fetch`, `read_file` and `journal`
are excluded — they are reads or trivial appends, and snapshotting before
every one of them would put a synchronous fsync on the hot path of the most
common actions. Phase 5's rate limiter should reuse this set or the existing
`meaningful_tools` set deliberately rather than introducing a third
overlapping definition.

### Snapshot failures are swallowed, loudly

`snapshot_self_state()` catches every exception, logs it with a traceback,
emits `self_state.snapshot_failed`, and returns `False`. Persistence exists to
protect the run; it must not be able to end one. A full disk should degrade
continuity, not kill the entity mid-thought. The same reasoning applies to the
restore path, which never raises either. Both are covered by tests that inject
failures.

### Bug fixed in passing: `GET /api/memories?query=...` raised TypeError

`routes.py` called `EpisodicMemory.retrieve(query, n_results=limit)`, but the
method's parameter is `limit`; any search through the API raised `TypeError`
while the no-query path worked, which is why the existing tests missed it.
Fixed in place per the engineering norms ("fix small ones in place and note
them"), with a regression test that exercises the query path.

### Observability: `reason` and `restore_path` are the provenance fields

Every snapshot carries a `reason` (`interval` / `shutdown` / `risky_op` /
`manual`) stored in the file itself and on the event, and every boot logs a
`restore_path` (`snapshot` / `no_snapshot` / `fresh_start_flag` /
`corrupt_snapshot` / `persistence_disabled`). These are the self-state
analogues of a decision's `parse_path`, chosen so that Phase 6's
`prometheus analyze` can compute continuity statistics — how often runs resume
versus cold-boot, how much lived experience a crash cost — from the JSONL log
without re-deriving anything. Per-cycle INFO lines are prefixed `[self_state]`
and carry the same fields, so an overnight run is greppable live.
