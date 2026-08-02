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

---

## Phase 2 — Give wanting an object (the goal layer)

### Goal valence records the outcome appraisal's shift, not the ambient mood

Each entry in a goal's `valence_history` is the `valence_shift` of the
action-outcome appraisal (`appraise_action_outcome`), roughly ±0.2 per
outcome — not the entity's global valence after the appraisal lands. The
global value is contaminated by everything else in the moment (decay toward
baseline, message sentiment, boredom), so using it would let an unrelated bad
conversation pause an innocent goal. The shift is the causal signal of the
outcome itself, which is exactly what "outcomes have stakes that change future
behavior" means. The frustration-pause threshold (`pause_valence_threshold:
-0.1`, mean of the last 5 entries, minimum 3 entries) is calibrated to that
scale: sustained failure averages −0.2 and trips it, one failure among
successes does not. Only `tool_use` outcomes couple in; messages and rest have
no outcome appraisal (zero shift) and recording them would dilute the window
with noise.

### Pending goals count against `max_active_goals`

The spec gates spawning on "active goals below max_active_goals". Counted
literally, review mode would break the cap: with nobody approving, ACTIVE
stays at zero and the entity spawns a new PENDING goal every cooldown forever.
So `can_spawn` counts ACTIVE + PENDING against the cap — pending goals are
goals-in-waiting, and review mode must not turn the operator's brake into a
spawn amplifier. PAUSED goals do NOT count: a paused goal's slot is exactly
what the frustration mechanism is supposed to free up.

### Bootstrap exception: with zero goals, any active drive may spawn

The spec says high novelty may spawn. But a freshly booted entity with no
goals and moderate novelty would sit objectless indefinitely — no goal means
no retrieval query, no goal context in prompts, and a breaker with nothing to
pursue. Judgment call resolved in favor of the four signatures (per the
plan's tie-breaker rule): when no ACTIVE or PENDING goal exists at all, any
drive above threshold may spawn, with the dominant drive becoming the default
motivation. Once the entity wants ANYTHING, the novelty-only rule applies.

### Spawning consumes the previous tick's thought

Goal selection must happen before THINK (the selected goal shapes the tick's
prompts) — so at spawn time, this tick's monologue does not exist yet. The
spawn therefore feeds on `_current_thought`, the previous tick's monologue,
which also survives restarts inside the self-state snapshot. This is
signature #1 doing real work for signature #4: the monologue feeds forward
into what the entity chooses to want. Consequence: a fresh boot needs one
think-tick before its first spawn, which tests account for.

### Progress extraction is heuristic, not LLM — for now

The spec allows "heuristic or LLM-extracted" progress. I chose heuristics:
artifacts are `~/projects/...` paths pulled from tool args and outputs by
regex; an open question is "addressed" when ≥60% of its content words appear
in the action's args+output; a next_action is "done" when its tool matches
the executed tool (the goal shaped the tick, so the tool it asked for counts)
or its description overlaps ≥60%. Reasons: an extra LLM call per action would
double the latency of every meaningful tick on a local model, and a
conservative false-negative-biased heuristic is safer than hallucinated
progress — an unaddressed question staying open costs staleness, while a
falsely-closed question silently completes a goal. Phase 4's background mind
is the natural home for LLM-graded progress review on its own cadence.

### Two-tier spawn defense, mirroring the decision engine

`maybe_spawn_goal` asks the LLM for structured output against
`GOAL_SPAWN_SCHEMA`; on exception or an unusable payload it builds a
heuristic goal straight from the monologue (first sentence as title, thought
as description, dominant drive as motivation, one exploratory next action).
The same reasoning as the decision engine's fallback chain: a silent
structured-output failure must not be able to leave wanting objectless. The
two paths are distinguishable forever via the goal's `origin` field
(`llm_structured` / `heuristic_fallback`) — the goal-layer analogue of
`parse_path`, present on the spawn event and in every goal listing.

### `relevance_boost` now re-ranks; the computation stays

The plan offered a choice: use `relevance_boost` or delete it. Deleting would
have removed the only mood-congruence mechanism the memory system has, which
cuts against constraint 3's spirit (wire dead subsystems up, don't delete
them). So retrieval now sorts by `distance - relevance_boost` (cosine
distance, lower is better), making mood-congruent recall real: the same query
returns happy memories first in a good mood and sad ones first in a bad mood.
Covered by a test that asserts the ORDER changes, not just the field's
presence.

### Completion requires resolved content plus at least one success

A goal auto-completes when its open_questions and next_actions are both empty
AND at least one recorded outcome succeeded. The success requirement blocks a
degenerate path: heuristic-fallback goals spawn with no open questions and a
single next action, and without the guard a single failed action whose tool
happened to match would "complete" the goal. Pause/abandon are the mirror
criteria: mean recent valence ≤ threshold pauses (cooldown
`pause_cooldown_ticks`, after which selection re-activates it), and a goal
about to be paused for the `max_pauses_before_abandon`-th time is abandoned
instead. Completion and abandonment remain reachable manually through status
changes if the operator needs them; only approve/reject got API endpoints
because that is the review-mode surface the spec names.

### Goal records live in SQLite; the snapshot carries references only

Exactly as Phase 1's decision anticipated: `data/goals.db` holds the
queryable collection (status filters, timestamps, counters), and
`GoalRefsSnapshot` in the self-state document carries `active_goal_id`,
live `goal_ids`, and `last_spawn_tick` (spawn-cooldown bookkeeping — without
it a restart right after a spawn would allow an immediate duplicate). On
restore the loop reattaches to the recorded active goal before the first
tick, so the restored goal shapes the first think-tick rather than waiting a
cycle for re-selection; selection then re-derives everything else from the
store. The store opens with `check_same_thread=False` because API handlers
(and their test clients) may read from a worker thread while the loop owns
all writes on the event-loop thread; sqlite3's serialized mode covers that.

### The breaker only forces args it can honestly derive

`_generate_forced_args`'s hardcoded "interesting projects to build" query is
gone. Forced args now come from the goal (top next_action, open question,
title, artifacts), or — with no goal — from the current thought. A tool whose
args cannot be honestly derived is skipped rather than faked: web_search with
no goal AND no thought yields nothing (the breaker moves to shell/journal,
whose workspace-inspection defaults are inspection, not invented intent), and
web_fetch is only forceable when a next_action carries an explicit URL,
because inventing a URL is worse than choosing a different tool. Unknown
tools keep the old empty-args behavior so custom registries still break out
of contemplation loops. Retrieval follows the same honesty rule: with no
active goal and no new messages, `_remember` skips the query entirely —
embedding similarity against telemetry was noise, and no memories is more
truthful than wrong memories.

---

## Phase 3 — vLLM provider (remote, two endpoints)

### `llm.primary` / `llm.background` are overlays on the `llm` block, not replacements

The spec says config "gains `llm.primary` and `llm.background` blocks (each with
provider, base_url, model, params)". The shape I chose keeps `llm` itself a
valid endpoint and treats the two named blocks as overlays: fields set at the
top of `llm` are shared defaults, each block overrides only the fields it
actually names (detected via pydantic's `model_fields_set`, so a block's own
defaults never masquerade as operator intent), and `background` unset means the
background mind shares the primary endpoint. Three reasons. First, the api_key,
timeout, temperature and decision_temperature are genuinely shared in the real
deployment — two vLLM processes on one host behind one key — and duplicating
them per block invites the classic drift bug where one endpoint keeps an old
timeout. Second, every existing config file, test and call site that reads a
flat `llm` block keeps working unchanged, so this is additive rather than a
migration. Third, `llm.primary.background` is meaningless, so a validator
rejects endpoint blocks that themselves declare endpoints instead of ignoring
them silently. Consumers must call `resolve_primary()` / `resolve_background()`
rather than reading `config.llm.base_url`; the two in-tree readers of raw
`config.llm` fields (`ConsciousnessLoop`'s decision temperature and the CLI
banner) were converted, since either would otherwise silently ignore a
per-endpoint override.

### Phase 3 resolves the background endpoint but does not open it

`PrometheusApp` resolves both endpoints, logs both at startup, and stores them
as `primary_llm_config` / `background_llm_config` — but it only constructs a
provider for the primary. The background mind is Phase 4's subsystem and owns
that provider's lifecycle (creation, cadence, `close()`); creating an httpx
client here that nothing reads and nobody closes would be new dead wiring in a
repo whose whole problem was dead wiring, and prewarming a GPU for a subsystem
that does not exist yet is worse than useless. What Phase 4 inherits is the
resolved config and a provider whose `health_check()` / `prewarm()` it can call
on its own endpoint with one line each.

### `guided_json` rejection latches off for the run; a parse failure does not

The two-tier structured path mirrors Ollama's, but a remote OpenAI-compatible
server fails differently from a local one: if the build has no guided-decoding
backend (or renamed the field, as vLLM has done across versions), tier 1 fails
with a 4xx on *every* decision, forever. So a 4xx specifically latches
`_guided_json_supported` off for the process lifetime and subsequent decisions
go straight to `response_format=json_object` — one wasted round trip per run
instead of one per think-tick, which on a 30B model is the difference between a
diagnostic and a tax. A parse failure or a 5xx does NOT latch: a single
malformed generation is not evidence about the server's capabilities, and
latching on it would silently downgrade the entity's best decoding path for the
rest of the night. Both paths are recorded in `last_structured_path` and on the
per-call INFO line (`path=guided_json` / `path=json_object_fallback`), which is
this subsystem's `parse_path` analogue.

### Empty content is recovered from `tool_calls` and `reasoning_content`

A vLLM server with a tool parser returns `content: ""` plus `tool_calls`, and
one with a reasoning parser can return `content: null` plus `reasoning_content`.
Both would read to the loop as "the entity said nothing", which is exactly the
silent-passivity failure mode this architecture keeps guarding against. The
provider serializes tool calls into the content (copying the Ollama provider, so
the loop's existing tool-intent detection sees them) and falls back to
`reasoning_content` when that is all the model produced. Order matters: real
content wins, then tool calls, then reasoning — the least-processed signal the
model actually emitted.

### A failed health check is loud, logged, and non-fatal

`health_check()` GETs `<base_url>/models` — the configured URL only, with the
same retry policy as generation, so a vLLM still loading weights gets ~17s of
grace — and never raises. If the endpoint is down, or up but not serving the
configured model, the boot continues with an ERROR/WARNING line and an
`llm.health` JSONL event carrying the outcome. Refusing to boot would be the
tidier engineering choice and the wrong one for this entity: the loop retries
every tick, the operator may simply be mid-restart on the inference host, and a
process that refuses to wake up cannot snapshot, cannot be inspected through the
API, and loses continuity. The same reasoning that made snapshot failures
non-fatal in Phase 1 applies here. `llm.prewarm` is emitted the same way, so
`prometheus analyze` can later separate "the run started cold" from "the run
started against a dead endpoint".

### Containment is enforced by construction and asserted by a test

The provider has exactly one host: the configured `base_url`, normalized to the
API root. There is no discovery, no probing, no secondary URL and no
health-check target other than the configured one — and because "don't add a
URL" is a rule a future session can violate by accident, `test_vllm.py` parses
the module's AST and asserts that no string literal outside docstrings contains
a URL other than the localhost default. `TestContainment` additionally asserts
that every request made across generate / structured / health / prewarm lands on
the configured base URL. The API key travels as a bearer header, matching vLLM's
`--api-key`, so credentials never appear in a URL or a log line.

### The example config now documents the two-endpoint vLLM deployment

`config.example.yaml` previously presented local Ollama as the deployment.
Phase 3 exists to make the remote two-endpoint vLLM topology real and Phase 4
requires it, so the example now leads with `provider: vllm` plus `primary`
(GPU 0, foreground) and `background` (GPU 1, background mind) blocks, with the
full Ollama and cloud configurations retained immediately below as commented
alternatives. Nothing was deleted. The URLs are placeholders in the same style
as the existing `vm.ssh_host` placeholder, because a config carrying a real
tailnet address does not belong in a public repo; a test asserts the example
still parses and still resolves two distinct endpoints, so the documentation
cannot silently drift from the code.

### Found dead: `consciousness.base_tick_rate` is documented but never read

Beyond the baseline audit: `_calculate_tick_rate` interpolates purely between
`min_tick_rate` and `max_tick_rate` by arousal; `base_tick_rate` has no reader
anywhere in the code, so "5.0 seconds between ticks" is documentation of
something that does not happen (at low arousal the loop actually ticks closer to
`max_tick_rate`). I did not wire it. Per the engineering norms this is the
"raise it rather than silently expand scope" case: the tick rate is a measured
mechanism, Phase 6's observation framework explicitly warns that temporal
findings are tick-rate coupled, and changing the cadence curve during a build
phase about LLM providers would invalidate cross-run comparisons for a reason
unrelated to the phase. What I did do is make the documentation honest — the
config docstring and `config.example.yaml` now say the field is not read and
which fields actually set the cadence — so nobody tunes a knob that does
nothing. Wiring it deliberately (anchoring the interpolation at baseline
arousal) is a good candidate for a later phase that is allowed to move
behaviour.

### Bug fixed in passing: the LLM provider was never closed on shutdown

`PrometheusApp._startup` created a provider and dropped the reference;
`_shutdown` stopped the loop and closed the event logger but never called
`provider.close()`, leaking the httpx client. Harmless with a local Ollama
socket, less so now that the client holds keep-alive connections to a remote
inference host across Tailscale. The app now keeps the provider on `self.llm`
and closes it after the loop stops, guarded so a dead endpoint cannot break
shutdown. Fixed in place per the engineering norms, covered by the end-to-end
startup test.
