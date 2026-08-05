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

---

## Phase 4 — The background mind

### Phase 3 has not run, so `llm.background` lands here — with field-level inheritance

> **Superseded at merge.** Phase 3 landed on main before this branch did, and
> its endpoint design replaced the one described below — `BackgroundLLMConfig`
> and `resolve_background_llm_config()` no longer exist. The reasoning is kept
> because the requirement it defends still holds and Phase 3's design satisfies
> it. See "Phase 4 reconciliation" at the end of this file.

Phase 4's note says it consumes "Phase 3's provider config", but Phase 3 is
still NOT STARTED: there is no `vllm` provider and no `llm.primary` /
`llm.background` split. The background mind cannot exist without a second LLM
handle, so this phase adds the smaller half of that config — `llm.background` —
and leaves the provider itself to Phase 3. Two deviations from the sketch, both
deliberate. First, there is no `llm.primary` block: the existing `llm` block IS
the primary, and inventing a synonym now would mean two names for one thing
until Phase 3 reconciles them. Second, `llm.background` is an override model
whose every field is optional and inherits from the primary rather than a full
config block, because block-level fallback alone has a nasty failure mode: an
operator who sets only `base_url` and `model` would silently get pydantic's
DEFAULTS for temperature, timeout and `num_ctx` — a 30-second timeout and a 2k
context on the endpoint doing the longest generations in the system. Field-level
inheritance means a two-line background block does exactly what it looks like it
does. `resolve_background_llm_config` collapses the two into one `LLMConfig`, so
Phase 3 can add the `vllm` provider without touching any of this. When no
background block is configured, the two minds share one provider object rather
than opening two clients against the same endpoint.

### The concatenation dream is kept as a fallback, not replaced

The phase says to "replace the string-concatenation `_combine_memories` path"
with an LLM call. I wired the LLM path in as the primary and kept
`_combine_memories` as the fallback tier instead of deleting it, because
constraint 3 says to wire dead subsystems up rather than remove them, and
because every other LLM-dependent path in this codebase (decisions, goal
spawning) has a two-tier defense for exactly the reason that applies here: a
background endpoint that is down or returning garbage must degrade the dream,
not eliminate dreaming. Which path produced a given dream is recorded forever in
`Dream.origin` (`llm_composed` / `concatenation_fallback`) — the dream-layer
analogue of a decision's `parse_path` — so a run's logs can report what fraction
of its dreams were real compositions, and `origin` never silently averages the
two together.

### The rest drive requests a dream; it no longer pays for one

A dream used to be string concatenation, so awaiting it inside `tick()` cost
nothing. It is now a full LLM generation on the background endpoint, which on a
local 30B model is tens of seconds — awaiting that on the hot path would stall
the entity mid-tick, which is precisely what "never blocking the foreground
loop" forbids. So the rest-drive trigger now calls `request_dream()`, a
synchronous flag-setter, and the background task composes the dream on its own
cycle. The old inline path is preserved verbatim for the case where no
background mind is running (disabled by config, or a bare loop in a test), so
the rest drive still produces dreams in every configuration — the behaviour is
added to, never removed. Covered by a test that asserts a tick completes in well
under the time a slow background LLM takes.

### The background mind does not eat its own output

Dreams and summaries are stored as episodes (that is the point — they must be
retrievable), which means they immediately become candidates to dream about and
consolidate from. Left alone, a quiet entity would spend its background cycles
recomposing yesterday's dreams into today's, and the knowledge graph would fill
with concepts extracted from its own prose. `DERIVED_SOURCES = ("dream",
"summary")` is excluded from dream, consolidation and summary input, so the
background mind always works on lived experience. Identity reflection is the
deliberate exception: it reads everything, because how the entity's own dreams
and summaries read back IS evidence about who it is.

### Consolidation's fallback tier is the baseline's dead writer, finally called

The baseline audit named `DreamingEngine.consolidate_to_semantic()` as dead
code — semantic memory's only writer, never invoked. Rather than leave it
orphaned beside a new LLM extractor, it became the fallback tier: LLM extraction
runs first, and on an exception or an unusable payload the word-frequency pass
runs instead, so a bad structured-output day still deposits some structure. This
satisfies the phase's "replacing or augmenting" in the direction constraint 3
prefers. Relations whose subject or object was not among the concepts the same
pass extracted are dropped rather than written, because `add_relation`
auto-creates missing endpoints as untyped `general` nodes — a model that names
one concept and three relations about it would quietly populate the graph with
nodes nothing ever verified.

### Identity reflection fails loudly instead of falling back

Every other LLM path here has a heuristic fallback. Identity reflection
deliberately does not: there is no honest heuristic for "what should this entity
now believe about itself", and a fabricated self-narrative or an invented trait
drift is worse than no mutation at all — it is unfalsifiable, it persists into
every future snapshot, and it corrupts the one signature (temporal continuity)
this phase exists to complete. So a failed reflection raises, the phase wrapper
catches it, and the cycle records `background.phase_failed`. The self stays
exactly as it was, which is the correct outcome when the mind that was supposed
to revise it did not work.

### One event type per identity mutation, not one lumped `identity_mutation`

The phase body names `identity_mutation` as an event type, but Hard Constraint 5
says "every identity mutation is a DISTINCT JSONL event type carrying
before/after values and the episode IDs", and Phase 2 read that same sentence as
`goal.spawned` / `.selected` / `.progress` / `.status_changed`. I followed the
constraint and the precedent: `identity.interest_added`, `.value_added`,
`.narrative_updated`, `.trait_drifted`, `.interaction_recorded`, each with
`state_before` / `state_after` populated and the motivating episode IDs in the
payload, plus a `background.identity_reflection` event summarizing the whole
pass. Phase 6's `prometheus analyze` can then count mutations by kind without
parsing a discriminator out of a payload. Trait drift events additionally record
what the model *requested* alongside what was *applied*, so a model repeatedly
straining against the ±0.02 cap is visible in the logs rather than silently
clamped.

### `record_interaction` only fires when there were interactions

The phase says to call `record_interaction` for the user relationship on every
reflection pass. Taken literally that would bump `interaction_count` and
`familiarity` every M cycles whether or not anyone spoke to the entity — an
entity left running overnight alone would wake up believing it had grown close
to someone. So the call is gated on the reflection window actually containing
episodes with `source` in `{"message", "chat"}`, and only those episode IDs are
cited as its audit trail. Familiarity should be a record of contact, not of
elapsed time.

### Compression deletes the originals, after writing them into the event log

"Compress old episodes into summary episodes to keep retrieval sharp" only
sharpens retrieval if the originals stop competing in the top-k, so the summary
pass deletes what it replaced. That is real data loss, so two things guard it.
The full content of every compressed episode is written into the
`background.summary` JSONL event BEFORE the deletion runs, making the log the
forensic record and the deletion reconstructible; and
`delete_compressed_episodes: false` turns the whole thing into a no-op deletion
for an operator who would rather keep everything. Only episodes older than
`summary_age_seconds` (default an hour) and only in batches are eligible, and
the existing forgetting curve already deletes low-retention episodes, so
deletion is not a new risk class in this codebase — just a newly deliberate one.

### Bugs fixed in passing

Two, both found by writing the background mind against them.
`EpisodicMemory.retrieve_recent` fetched `limit * 3` rows and sorted THAT page
by timestamp, but ChromaDB has no ordering guarantee — once the collection
outgrew the page, "recent" returned whatever rows Chroma handed back first. It
now sorts the whole collection. The same method also never returned
`emotional_valence`, so `DreamingEngine._select_memories_for_dream` weighted
every memory as emotionally neutral and every dream's `emotional_tone` came out
"neutral" regardless of what it dreamt about; a regression test now asserts a
dream about failures reads as negative. Separately, `SemanticMemory` opened its
SQLite connection without `check_same_thread=False`, so any read of the
knowledge graph from an API handler's worker thread raised
`ProgrammingError` — the same fix Phase 2 applied to `GoalStore`, for the same
reason, now that semantic memory has both a writer and a reader.

### `GET /api/background` exists because the subsystem is otherwise invisible

Every other cognitive subsystem — drives, emotions, identity, goals — has a
state endpoint. The background mind is the only one that runs off the tick and
is failure-isolated, which means without an endpoint its state is visible only
in the JSONL log, after the fact. The endpoint returns cadence, running totals,
the last cycle's report and recent dreams, and is what Phase 6's Background Mind
UI panel should read from.

---

## Phase 4 reconciliation — merging the background mind onto Phase 3's config

Phase 4 was branched before Phase 3 merged, so it never saw the `vllm` provider
or the `llm.primary` / `llm.background` endpoint split. Both phases therefore
built the same thing independently: a background endpoint config with
field-level inheritance from the primary block. This entry records how the two
were reconciled at merge.

### Phase 3's endpoint design wins; Phase 4's config half was deleted

Removed from `config.py`: the `BackgroundLLMConfig` model and
`resolve_background_llm_config()`. What remains is Phase 3's design —
`LLMConfig.primary` / `.background` as nested `LLMConfig` overlays, resolved via
`resolve_primary()` / `resolve_background()`.

The two designs agreed on the property that matters, and both were written
defending it: a background block naming only `base_url` and `model` must
inherit the primary's temperature, timeout and context settings rather than
silently acquiring pydantic's defaults. Phase 4 secured it with an
all-`None` override model; Phase 3 secured it with `model_fields_set`, which
distinguishes "the operator set this" from "pydantic defaulted this" without
needing a parallel model whose fields must be kept in sync with `LLMConfig`.
Phase 3's version also carries `role` (so log lines and `llm.health` /
`llm.prewarm` events name which mind an endpoint serves), `extra_params`, a
validator rejecting nested endpoint blocks, and the `has_distinct_background()`
predicate. It is strictly the more capable of the two, and it was already on
main with the provider that consumes it.

The merge hazard worth recording: this was **not** a merge conflict. Both phases
added a field literally named `background` to the `LLMConfig` class body, far
enough apart that git combined them without complaint. In a Python class body
the later binding wins, so Phase 3's field survived, Phase 4's
`BackgroundLLMConfig` became unreachable, and `resolve_background_llm_config()`
— still called from `server.py` — would have run against a Phase-3-shaped
object, splatting a full `LLMConfig`'s defaults over the resolved endpoint and
silently pointing the background mind at `provider="anthropic"` instead of the
configured vLLM server. A clean merge, a successful import, and a wrong runtime.
Auto-merged config models deserve the same scrutiny as conflicted ones.

### The background mind now opens its endpoint; Phase 3 deliberately did not

Phase 3 resolved both endpoints and opened only the primary, on the grounds
that creating a client nothing reads and nobody closes would be new dead wiring.
That reasoning expires here: the background mind is the reader, and it owns the
handle's lifecycle. `_startup` now opens a second provider from
`background_llm_config` — health-checked and prewarmed like the primary — but
only when `has_distinct_background()` is true. Without a `background` block the
two configs are identical, so the minds share one provider object rather than
opening two connections to the same server.

Phase 3's `_prewarm_llm(llm, endpoint: LLMConfig)` signature was kept over
Phase 4's `(llm, model: str | None)`: passing the resolved endpoint is what lets
prewarm and health-check events record which mind they belong to. Shutdown
closes both handles through one loop that dedupes by identity, so a shared
provider is closed exactly once — replacing the two independent close blocks the
merge produced. The vLLM boot test that asserted "exactly one provider was
opened" was documenting Phase 3's temporary state, not an invariant; it now
asserts one provider per configured endpoint, with a companion test covering the
shared-provider path.

---

## Phase 5 — Safety rails (the in-repo half of containment)

### The rate limit is enforced at one choke point, after every decision path

`_decide` has six exits — structured, freeform fallback, heuristic,
intent-followup, cooldown redirect and circuit-breaker forced — and a rail
applied inside any of them is a rail some future exit forgets. So the limiter
runs in `tick()` on whatever `_decide` returned, before the decision is
recorded or acted on. The consequence worth stating: **the circuit breaker is
rate limited too.** That looks wrong for a second (the breaker exists to stop
contemplation loops, and the brake pushes the entity back into one) and is
right on reflection: a forced action is still an action, the breaker is a
*productivity* mechanism and the limiter is a *containment* mechanism, and a
containment rail that any one code path can talk its way past is not a rail.
The visible behaviour of a braked entity is a run of `rate_limited_rest`
decisions with `ticks_since_action` climbing — loud, greppable, and bounded in
actions/hour, which is the quantity that costs anything. A test asserts the
breaker cannot route around it, because that is the property a future session
is most likely to break by "fixing" the interaction.

### The limiter charges only `MEANINGFUL_TOOLS`, and reuses the breaker's set

Phase 1's decision asked Phase 5 to reuse `RISKY_TOOLS` or `meaningful_tools`
rather than invent a third overlapping definition. I hoisted the loop's inline
`meaningful_tools` literal into `core/safety.py` as `MEANINGFUL_TOOLS` and both
the circuit breaker and the limiter now read it — one definition of "real
action", so they cannot drift. `RISKY_TOOLS` was the wrong set here: it is
about what to snapshot before (things that can hang or crash mid-action) and it
includes `api_call` while excluding `web_search`/`web_fetch`, which inverts the
rate limiter's concern. Journalling and messaging stay unlimited on purpose:
the rail bounds what the entity does *to the world*, never how much it thinks,
remembers or talks. Because the substitution produces a REST rather than a
TOOL_USE, goal-valence coupling (which keys on tool outcomes) never sees it —
the operator's brake must not read as the goal's failure and pause a healthy
goal. Covered by a test.

### The rolling window is persisted in the self-state snapshot

A budget that resets on restart is not a budget, and the scenario the limiter
exists for — a runaway entity — is exactly the scenario in which something is
restarting the process. `LoopSnapshot` gained `action_rate_window`:
`(timestamp, tool)` for each action still inside the window. Timestamps are
absolute, so entries that expired while the entity was down are dropped on
restore and a long outage legitimately returns a full budget. The field is
optional with an empty default, so Phase-1..4 snapshots restore unchanged
(tested). This is the same reasoning that put the failed-command memory in the
snapshot in Phase 1: state the entity accumulated by acting belongs to the
entity, not to the process.

### The kill file halts cognition and leaves the API up

"Halt cleanly" could mean stopping the process. It doesn't here: the loop and
the background mind stop, and the FastAPI server keeps serving. Two reasons.
An operator who has just stopped the entity almost always wants to *look at
it* — `GET /api/state`, `/api/goals`, `/api/safety` — and a dead process
answers nothing; and killing the process is already solved (`systemctl stop`),
so a second mechanism that does the same thing worse adds nothing. The risk
this creates is a halted entity that looks identical to a crashed one, so the
halt is stated in three places: `halted_by_kill_file` on the state model, the
`/api/safety` endpoint, and one `safety.kill_file` event with whatever note the
watchdog wrote into the file.

### The kill file is checked at boot as well as at tick start

The phase says "if `data/STOP` exists at tick start". Taken literally, a
watchdog that stops the entity is undone by the next `Restart=on-failure`: the
process comes back, restores its self, and starts ticking with the brake still
on. So `start()` checks first, before the restore, and refuses to start the
clock. The boot check deliberately does **not** snapshot, unlike the tick
check: nothing has been lived or even restored at that point, and writing there
would put a freshly-config-built self over a good one — the same hole
`stop()`'s "did this session live" guard closes in Phase 1. Removing the file
and restarting resumes normally; so does calling `start()` again in-process,
which clears the stale halt flag.

### An unreadable kill file still halts (fail closed)

`KillFile.read()` returns a stamp even when the file exists but cannot be read,
with `readable: false` and the OS error in the note. The alternative — treat an
unreadable brake as no brake — fails open in precisely the situation where
something is already wrong with the filesystem the entity is writing to. The
one case that returns "no brake" is `FileNotFoundError` between `exists()` and
`read()`, which is a real removal racing the check, not an error.

### The outbound audit fires before the request, and covers `web_search` too

The phase names `web_fetch` and `api_caller`. I added `web_search` as well,
because the doc this phase also writes tells the operator that `net_request` is
the egress record, and a search tool that reaches three providers (Brave, the
`duckduckgo_search` library, the DDG instant-answer API) would have left that
claim false. Each provider attempt emits its own event with a `provider` field,
so a search that falls through all three leaves three entries — including the
library path, where the request is made inside a dependency and the event is
honestly an intent-to-request against a known host rather than a URL this repo
builds. Auditing happens *before* the request (a fetch that hangs, crashes the
process or is dropped by the host firewall is exactly the one worth having in
the log) and after `api_call`'s domain allowlist (a refused call never opens a
connection, so recording it as a request would be a lie; the refusal is already
in the tool result). Headers and bodies are never logged — they carry
credentials, and the destination is what the audit is for. The sink is passed
in rather than imported, and `test_safety.py` asserts `PrometheusApp._startup`
wires it into all three tools, because a network tool registered without it
would silently make unaudited requests.

### `GET /api/safety` exists for the same reason `/api/background` does

The rails are the one subsystem whose *normal* state is invisible: nothing
happens, no action is refused, no file appears. When they do fire, the entity
either stops acting or stops entirely — and from the outside that is
indistinguishable from a wedged loop or a crash. The endpoint reports the
window (spent, remaining, when the next slot frees), the kill file (armed,
present, the note) and `halted_by_kill_file`, which is the field that tells an
operator "stopped on purpose". It is also what Phase 6's UI should read for a
safety panel, and what a watchdog can poll if it prefers HTTP to grepping the
log.

### `max_actions_per_hour` keeps its name even though the window is configurable

The knob pair is `max_actions_per_hour` + `window_seconds`, which is mildly
inconsistent if someone sets the window to 1800s. I kept the spec's vocabulary
because "the forced-action rate" and "actions per hour" are the phrases this
project's logs, docs and future analysis CLI use, and a config field named
after the plan is greppable from the plan. The docstring and
`config.example.yaml` state the coupling explicitly: the cap is measured over
`window_seconds`, which is an hour by default, and halving the window halves
the permitted rate.

### The rails must not be able to end a run

Both follow Phase 1's precedent for persistence: `_check_kill_file` catches
everything and continues on error, the limiter is pure arithmetic over a
deque, the audit swallows sink failures, and every event write goes through
`EventLogger`, which already swallows its own. A safety rail that can crash the
loop converts a bounded problem into an unbounded one. The one deliberate
exception to "never block" is the kill file, which is *supposed* to stop the
entity — and even that path snapshots first, so a halt costs nothing but the
tick it interrupted.

### Review mode was verified, not changed

Phase 2 built review mode fully; this phase's job was to verify it end to end,
so `test_safety.py::TestReviewModeEndToEnd` drives it through the HTTP surface
only: spawn under `review_mode: true` → the goal is `pending` and
`select_goal` returns None → `POST /approve` → it is selected and shapes the
tick → the `goal.status_changed` event carries before/after. The rejection path
and the "pending goals hold a slot against `max_active_goals`" property (Phase
2's anti-amplifier decision) are covered the same way. No production code
changed, which is the outcome that verification was supposed to produce.

---

## Phase 6 — Say true things (docs, hygiene, analysis, UI)

### The analysis module owns the statistics; the CLI is a wrapper, and so is the watchdog

The phase asks for `prometheus analyze` "as an importable module with a thin CLI
wrapper, so the host-side watchdog can reuse the same computations". I took that
literally in both directions. `prometheus/analysis.py` holds every computation
and returns a pydantic `RunAnalysis`; `main.py` adds argument parsing and
printing and nothing else; and OPERATIONS.md's watchdog script — which Phase 5
wrote as a `grep` with a "replace this once the module exists" note — now calls
`prometheus analyze --since 30m --json` and thresholds on the same fields the
run reports print. The reason this matters beyond DRY: a watchdog with its own
definition of "too busy" will eventually disagree with the paper that says the
night was normal, and there is no way to tell which one was wrong. One
implementation means the brake fires on the number the report shows. The
heartbeat check stayed a `stat` on the log file, deliberately — the one check
that must work when the package itself is broken cannot import the package.

### Absent statistics are reported as absent, never as zero

`forced_action_rate` is `None` on a run with no decisions, not `0.0`;
`failure_rate` is `None` when nothing was graded; a log with no ticks says so in
`warnings` rather than rendering a report full of zeros. The failure mode being
avoided is the one this whole phase is about: a number that reads as a finding
("the forced-action rate was zero!") when it is really an absence of data. The
same principle drives the `warnings` list — unparseable lines, missing
`parse_path`, ungraded tool uses and a log with no timestamps are all surfaced
in the report instead of silently shrinking the denominators.

### Tool outcomes became a logged field, with a fallback for older logs

Tool failure rates were computable only by string-matching `"Error:"` at the
front of a tick's `result`, which is a formatting detail of `_act` masquerading
as a data schema. `consciousness.tick` events now carry `tool_name` and
`tool_success` explicitly. But `prometheus analyze` must stay able to read the
v1-era logs the observation papers are written from, and those predate the
field — so the analyzer falls back to the `Error:` prefix when `tool_success` is
absent, and counts a use with neither as `unknown_outcome` rather than guessing.
An added field plus a fallback keeps every historical run analyzable, which is
the point of building the tool at all.

### Mood is reported continuously; labels are reported second, and labelled as cuts

`docs/observations/README.md` names bucket boundaries as one of three
cross-cutting artifacts, so the analysis had to not commit the artifact itself.
The report prints mean/median/stdev/range/p10/p90 for valence, arousal and
dominance first, and the distribution of the loop's mood *strings* underneath a
heading that says out loud they are threshold cuts of those values rather than
measurements. Drive trajectories are in seconds since run start for the same
reason — the second artifact is tick-rate coupling, and a trajectory indexed by
tick silently changes shape when the cadence curve changes.

### The transcript is entity-owned state, so it rides in the snapshot

The phase says to "maintain a rolling conversation transcript and pass it
through to `generate_chat_response`". I put the transcript in `LoopSnapshot`
alongside the in-flight thought, which makes a conversation survive a restart.
The reasoning is Phase 1's line about what belongs to the entity rather than to
the process: what was said to it and what it said back is exactly the kind of
lived state that made the baseline's restart amnesia feel like a stateless
chatbot wearing a self. It is bounded by `consciousness.chat_history_turns`
(default 20 turns), the bound is re-applied on restore so lowering the knob
takes effect on the next boot rather than being pinned by an old snapshot, and
the field is optional, so Phase-1..5 snapshots restore unchanged.

### The entity answers the newest message, with the earlier ones as context

`_think` previously answered `perceptions.new_messages[0]` and dropped the rest
of a tick's messages from the prompt entirely. With a transcript that is no
longer necessary: every message the tick drained joins the conversation, and the
entity answers the *last* one with the others behind it. When two messages land
in one tick — "wait, ignore that" followed by the real question — answering the
first and never seeing the second is the wrong reading of both. Roles are
normalized at append time (`assistant` for anything the entity said, `user` for
anything said to it), because the prompt builder maps "not user" onto the
assistant side, and an unnormalized role like `operator` would put a human's
words into the entity's own mouth.

### `panel_dict` is the display shape; `summary_dict` stays the event shape

The Goals panel needs a goal's content — description, open questions, next
actions, artifacts, recent progress, and the valence series behind the
sparkline. `summary_dict()` is deliberately all counters because it is written
into `state_before`/`state_after` on every goal event, and fattening it would
fatten every event in the log. So `Goal.panel_dict()` adds the content on top of
the summary for `GET /api/goals`, with previews capped and the valence series
capped at 20 points. Additive keys mean anything reading the summary shape keeps
working, and a test pins both halves.

### The Observer's new panels are event-driven, with a slow poll as a floor

Both panels read a REST endpoint and refresh when the WebSocket says the
underlying thing changed — `goal.*` for the Goals panel, `background.*` and
`identity.*` for the Background Mind feed, all newly forwarded by the WebSocket
with the emitting subtype attached. A tick-driven poll with a 20–30 second floor
sits underneath, so a missed event degrades to "stale for half a minute" rather
than "stale until reload". The background mind's bus payloads were widened to
carry a compact version of what each phase produced (the dream's text and
themes, the concepts consolidated, a mutation's before/after and its motivating
episode IDs); the JSONL event remains the full record. The identity payload
carrying its episode IDs is Hard Constraint 5 reaching the UI: a self-revision
shown without the evidence that motivated it is exactly the unauditable
mutation the constraint forbids.

### Pending goals open by default under review mode

Cards are collapsed except the active goal — and, when review mode is on,
pending ones. A pending goal is a request for a human decision, and approving a
goal you have to click to read is not review. It is a small UI default that
decides whether the operator's brake is actually used.

### The three root PNGs were relocated and described as what they are

Two of the three are not measurements. `tension_dance.png` and
`convergence_visualization.png` carry real drive values in their legends but
plot smooth sinusoids over a made-up time axis — illustrations, not logged
trajectories; only `drive_state_analysis.png` is a state snapshot. They moved to
`docs/images/` and the README says exactly that about each one, because a
repository whose current phase is about distinguishing measurement from
mechanism cannot ship three plots that look like run data without saying which
ones aren't. They were kept rather than deleted (constraint 3), and they are
deliberately NOT filed under `docs/observations/`, whose whole rule is that
nothing appears there except operator-supplied measurements.

### The observations README is a specification with no content of its own

The phase forbids inventing numbers, results or observations, and the honest way
to hold that line was to make the directory's README a spec: the required
header (with the commit hash as the load-bearing field), the three epistemic
statuses with the evidence each demands, the three cross-cutting artifact
checks, and an inclusion checklist. It states what the v1 architecture did and
did not have — from the baseline audit's verified findings, not from the runs —
so a reader can tell which mechanisms existed when a number was measured. A test
asserts the directory contains nothing but that README, so an invented paper
cannot arrive quietly.

### The README is tested where it can be

"A technical reader who greps the code finds the README accurate" is a claim
that decays with every commit, so `tests/test_docs.py` pins the parts a test can
check: every local link resolves, every path cited in the implementation-status
table exists, the provider list matches what `create_provider` can build, the
tool list matches what `_startup` registers, no `prometheus` subcommand is
advertised that the CLI does not implement, the removed overclaims stay removed
(the old system-prompt phrase may appear exactly once, in the sentence saying it
was removed), and the live system prompt itself makes no consciousness claim.
The status table's "Not wired" rows are asserted too — a future session that
wires procedural memory will have to update the README to make the suite pass,
which is the intended trap.

### Found dead, raised not fixed: procedural memory and the forgetting curve

Beyond the baseline audit's list. `ProceduralMemory` is still instantiated by
the loop and read by nothing — the baseline audit named it, no phase wired it,
and wiring it now means designing what a "skill" is, when one is written and how
it competes with the goal layer's next actions; that is a subsystem, not a
small fix. `ConsolidationEngine.apply_forgetting()` — the Ebbinghaus retention
decay over *stored* episodes — also has no caller: what actually runs is the
importance threshold at consolidation time (low-importance working-memory items
are dropped) plus the background mind's summary compression. Giving the
forgetting curve a caller would change what the entity remembers over a long
run, which is a measured mechanism and a cross-run version confound of exactly
the sort this phase's observation framework warns about. Both are raised here
and stated in the README's status table as *Not wired* / *Partial* rather than
silently fixed or silently omitted, following the same reasoning Phase 3 applied
to `consciousness.base_tick_rate`.

### What the system prompt now claims

"An autonomous digital entity with drives, memories, and continuity across
sessions" — every noun in that sentence points at a module. The replaced version
asserted "genuine inner experience", which is unfalsifiable, unnecessary, and
the one claim the architecture cannot check about itself; the four signatures
are a stronger frame precisely because each of them is a property you can go and
verify in the code. A test in `test_prompt_builder.py` asserts the phrase cannot
return, and another asserts the prompt contains no "conscious"/"sentient"
language, because this is the kind of line that gets "improved" back.

---

## Post-phase fixes — API exposure, duplicate goals, attribution, test prerequisites

Four fixes made after Phase 6, outside the phase sequence. They are recorded
here for the same reason the phase entries are: each is a judgment call that a
later session could otherwise "simplify" back.

### The API binds loopback by default, because it has no authentication

`server.host` was `0.0.0.0`. The Observer API has no auth of any kind — no
token, no password, no per-endpoint check — and it is not a read-only surface:
`POST /api/chat` speaks to the entity as its operator (an input it trusts more
than a fetched page), the goal approve/reject endpoints are the exact lever
review mode exists to hand a human, and `POST /api/config` rewrites drive
thresholds and the tick cadence on the running process. Bound to `0.0.0.0` on
the LXC, all of that was reachable from every interface the container had. The
default is now `127.0.0.1`, and the reasoning for making it a *default* rather
than a documented recommendation is that a default which is only safe when a
firewall is also correct is not a safe default: containment in this project is
explicitly layered (`docs/OPERATIONS.md` §2 restricts the LXC's *outbound*
reach; nothing was restricting inbound), and the layer inside the process is
the one that cannot be forgotten during a rebuild. Exposure stays possible and
is a one-line change — `server.host` in `config.yaml` or `prometheus start
--host` — with OPERATIONS.md §8 recommending an SSH tunnel first and a single
tailnet address (never `0.0.0.0`) behind the existing ACL second. Because a
silent exposure is the failure mode that matters, a non-loopback bind now
prints a `WARNING` at startup and logs `[server] API bound to … with no
authentication`; `_is_loopback` treats anything unparseable — a hostname, an
empty string — as exposed, since a spurious warning costs nothing and a missed
one costs everything. Note the deliberate asymmetry with §3, where vLLM binds
the tailscale address *and* requires an API key: the entity must reach its
inference endpoints across the tailnet, but nothing needs to reach the Observer
API except the operator. CORS was left as it is; `cors_origins` restricts
browsers, not `curl`, and treating it as access control is how this class of
hole gets rationalized.

### The duplicate-goal guard lives in `can_spawn`, and needs the candidate to work

The failure mode: a model that keeps returning a similar spawn payload creates
near-identical goals up to `max_active_goals`, and selection then thrashes
between them — staleness boosts whichever was NOT just picked, so the tie
rotates every tick and none of them accumulates the investment that makes a
goal an object of wanting rather than a title. The guard is a similarity check
in `can_spawn`, which required extending it: the existing signature
(`tick_number`, `drives`) is evaluated *before* generation, when there is no
candidate to compare. So `can_spawn` gained optional `title`/`description`
arguments and is called twice — once as the pre-generation gate it always was
("may the entity want something new"), once after generation ("is this a thing
it already wants"). Keeping both questions in one method was deliberate: a
separate `is_duplicate` check called from `maybe_spawn_goal` would leave two
places that decide whether a spawn happens, and the next session to add a
spawn path would find only one of them.

Similarity is symmetric content-word overlap (Jaccard), not the existing
directional `word_overlap`. Directional overlap answers "how much of this
question did that action address", which is right for progress extraction and
wrong here: a two-word title sits entirely inside a longer unrelated one and
scores 1.0. `goal_similarity` takes the stronger of two readings — titles
alone, and the whole title+description body — because two goals sharing a title
are the same object whatever their prose says, while a reworded title over an
unchanged description is the same goal with a new label; the body reading also
covers heuristic-fallback goals, whose title is just the first sentence of
their description. The threshold is `goals.duplicate_similarity_threshold`,
default 0.6, matching the 0.6 the progress heuristics already use; above 1.0
disables the guard, since a fraction cannot reach it.

Three boundary calls. **PAUSED goals count as duplicates** even though their
slot is deliberately free (Phase 2): without that, the entity would
frustration-pause a goal and immediately respawn its twin, routing around the
one mechanism that ends unproductive pursuit. **COMPLETED and ABANDONED goals
do not** — they are history, not the present, and returning to something once
finished or given up on weeks later is a real decision, not a duplicate; the
spawn cooldown already bounds how fast that can happen. **A suppressed spawn
restarts the spawn cooldown**, which is the least obvious of the three: the
attempt already cost a structured generation, and without it a model stuck on
one payload would burn one every think-tick for as long as novelty stayed
high — trading duplicate goals for a per-tick tax, which is not a fix. The cost
of that choice is that a false positive delays a legitimate new goal by one
cooldown; it is bounded, it is logged, and it cannot leave the entity
objectless, because with no live goals there is nothing to duplicate and the
bootstrap path is untouched. Suppressions are audited as `goal.spawn_suppressed`
carrying the rejected candidate, the goal it duplicates and the score, filed
against the existing goal, and counted by `prometheus analyze` as
`goals.spawns_suppressed` — so "how often did the model try to want the same
thing twice" is a run statistic like the forced-action rate, not a grep. It is
deliberately not folded into `spawned`: a refused duplicate is not a spawn, and
a guard that quietly makes a run look calmer than it was would be the same
mistake as reporting an absent statistic as zero.

### `test_spawn_cooldown` was given a second payload, not a weakened assertion

The guard broke exactly one existing test, and how it was fixed matters. The
test spawned three times from a mock LLM returning one payload, so its third
spawn was a duplicate. The engineering norms forbid weakening a test to pass;
the fix therefore keeps every assertion and gives the third attempt a genuinely
different goal (`SECOND_SPAWN_PAYLOAD`), so the test still measures the
cooldown and nothing else. That the test needed changing at all is the
interesting part: it was quietly documenting the old behaviour — that the same
goal could be spawned repeatedly once the cooldown elapsed — which is the bug.

### Authorship: Sergio Avila, not "Prometheus Community"

`pyproject.toml`'s `authors` and the LICENSE copyright line both named a
"Prometheus Community" that does not exist. There is one author. The name in a
LICENSE is the party granting the MIT permissions, so a placeholder there is
not cosmetic — it makes the grant ambiguous. The example plugin's manifest
(`plugins/example_plugin/plugin.yaml`) carried the same phantom author and was
corrected with them: it is the third and last tracked occurrence, and leaving
one behind would have made the other two look like a partial rename rather
than a decision.

### The README states what a fresh clone needs before the suite is green

Two prerequisites were folklore. ChromaDB downloads its default embedding model
(~80 MB of ONNX) the first time a collection is used, so a fresh clone needs
network once for the memory tests — and the failure without it looks like a
hang, not a missing dependency. And each Chroma collection holds several file
descriptors while the suite creates one per temp-directory fixture, so a stock
`ulimit -n` (256 on macOS, often 1024 on Linux) fails partway through with
EMFILE, surfacing in whichever unrelated-looking test happens to cross the
limit. Both are now in the README's Tests section with the `ulimit -n 4096`
incantation, and `tests/test_docs.py` pins them, because the definition of done
for the whole engagement begins "from a fresh clone: tests green" and an
undocumented prerequisite makes that claim false for everyone but its author.

---

## Build Plan 2 — Phase A — Harden the field fixes

### The audit: all four fixes exist exactly once; one of them was two-thirds applied

The phase opens by asking whether the four live edits survived as single
implementations rather than as parallel copies of a merge. They did: one
`WHAT JUST HAPPENED` block with one call site and one context builder feeding
it, one fetch-next hint, one `ddgs` import. The empty-search fix is the
exception, and not in the way the question anticipated — it was not duplicated,
it was *incomplete*. `_brave_search` and `_ddg_search` were corrected to return
`success=False`; `_ddg_instant_answer`, the last-resort provider, still
answered an empty result set with `success=True` and the prose "No results
found for '<query>'. Try simpler or more specific terms." That is precisely the
defect the fix exists to remove: a non-answer that reads to the entity as an
accomplished search, feeding curiosity with nothing and inviting the same query
again. I completed the fix rather than writing a test that documents two
providers being honest and one not, and hoisted the contract into a single
`no_results(query, source)` helper so a fourth provider cannot be added with a
fourth opinion about what "nothing found" means. Nothing was removed: the same
sentence still reaches the entity, as an error it can act on rather than as an
output it can mistake for information. A test asserts the string appears
exactly once in the module.

### The `ddgs` fix was inert on any fresh clone until `pyproject.toml` agreed

`web_search.py` imports `ddgs`; `pyproject.toml` declared
`duckduckgo-search>=8.0.0`. Both statements were true and together they were a
bug: `pip install -e .` installed a package the code no longer imports, so the
library provider raised `ImportError` inside `run_in_executor` on *every*
search, the exception handler logged a warning, and the tool degraded silently
to the instant-answer API — which, per the entry above, then reported its
emptiness as success. The deployment happened to have `ddgs` installed by hand,
which is why the field fix looked like it worked. Hardening a fix means making
it true for someone who clones the repo, so the declared dependency is now
`ddgs>=9.0.0`, and a test parses `pyproject.toml` and asserts the declared name
matches the imported one. This is the same class of hazard as the Phase-4
config merge recorded above: two files that must agree, no mechanism forcing
them to, and a failure that presents as degraded behaviour rather than as an
error.

### Dead URLs go in the existing failed-action memory, not a second store

The phase says failed fetches "enter the existing failed-command memory keyed
by normalized URL", and taking that literally paid for itself. A failed
`web_fetch` appends `(normalize_url(url), error, tick)` to the same
`_failed_commands` list that holds failed shell commands, which means the
warning the entity reads in its next perception summary and the block that
refuses the re-fetch are the *same entry* — they cannot disagree, they restore
together in the self-state snapshot, and no new bookkeeping had to be invented.
The consequence to know about: that list keeps only the last ten failures, so a
busy run can age a URL out early and `search.fetch_block_ticks` is a ceiling on
how long a page stays blocked rather than a guarantee. I chose that over
lengthening the list (which would change an existing mechanism for a reason
unrelated to this phase) and over a parallel dictionary of blocked URLs (which
is exactly the second definition the plan's "no parallel implementations"
instruction is warning about). The knob is in **ticks**, not seconds, for two
reasons: what is being bounded is retries — at most one fetch decision happens
per tick — and the memory it reads already keeps tick numbers, so a second time
basis inside one tuple would have meant changing the snapshot schema to carry a
timestamp nothing else needed.

### A suppressed fetch is a failed action, not a WAIT and not a rate-limit rest

The obvious implementation of "don't re-fetch" is to drop the decision, and it
is wrong here for the reason this whole build plan exists: F3 is a bug report
about a chosen action silently becoming a WAIT with no feedback. So a
suppressed fetch still returns an action result, and the result is a sentence
naming the page, the tick it failed on, the error it failed with, how many
ticks the block has left, and what to do instead — which lands in
`last_action_result`, and therefore in the next tick's WHAT JUST HAPPENED
block, in the entity's own words back at it. It is deliberately shaped as a
failure, so the outcome appraisal, the drive frustration path and the goal's
valence history all see it: a goal whose next action points at a dead page
genuinely is not working, and should lose selection weight. That is the
opposite of the Phase-5 call for the rate limiter, where the substitution was
kept out of goal valence because the operator's brake is not the goal's fault —
and the distinction is the point. A dead URL is the entity's own evidence about
the world; a rate limit is somebody else's decision about the entity.

### A suppression never re-records the failure, and never costs budget

Two small choices with large consequences. The suppression path does **not**
append a new entry to the failure memory: refreshing the timestamp every time
the entity reached for the page would make the first 403 permanent, converting
a bounded steering nudge into a lifetime ban that no test would ever notice
because the mechanism would look like it was working. A test drives four
suppressions inside a five-tick window and asserts the block still expires on
the original schedule. And a suppressed fetch is checked *before* the rate
limiter's charge, so it spends none of the action budget: nothing left the box,
so nothing was spent on the world, which is the quantity Phase 5 said that rail
measures. The cost of that choice is that a stubborn entity can attempt blocked
fetches for free; it is bounded by the block window, it is loud in the log, and
every attempt hands back the explanation, which is a better answer than
charging the entity for an action that did not happen.

### The suppression is a `tool.*` event, because it is not a safety rail

`safety.rate_limited` and `safety.kill_file` mean "the operator's containment
refused this". A dead-URL block is the entity steering itself on its own
evidence, and filing it under `safety.` would blur the one namespace whose
whole value is that every entry in it is a rail firing. So the new event type
is `tool.fetch_suppressed`, carrying the suppressed args, the normalized URL
key, the remembered error, the tick that failed and the ticks remaining;
`prometheus analyze` counts it as `tools.fetch_suppressed` with a per-URL
breakdown, following the `goals.spawns_suppressed` precedent that a suppression
should be a run statistic rather than a grep. It is counted separately from
tool uses and from `net_request`s on purpose: a suppression ran no tool and
opened no socket, so folding it into either would inflate both the failure rate
and the egress record with events that did not happen.

### The circuit breaker gets no exemption — and its last resort was one tool short

A forced action is still an action (Phase 5's finding about the rate limiter),
so the breaker must not be able to force a fetch of a page the block is
refusing: a goal whose top `next_action` carries an explicit dead URL would
otherwise re-request it every time contemplation tripped the breaker, which is
the exact loop this mechanism exists to end. The block is applied inside
`_select_forced_action`'s `derive()` closure, so it reuses the existing "skip
any tool whose args cannot be honestly derived" path rather than adding a
second refusal site. Writing the test for it surfaced a pre-existing bug worth
recording: after the per-drive preferences and the non-journal sweep, the last
resort tried `available_tools[0]` **only**, so a registry whose first tool
could not derive args (a blocked URL, a `web_search` with no goal and no
thought) returned no forced action at all even when journal was sitting right
there. Fixed in place per the engineering norms by iterating the list instead
of indexing it — a strict superset of the old behaviour, since the first entry
is still tried first.

### `sys.executable`, resolved per call, and what "no bare python in tools/" means

`code_executor` spawned `"python"`, which does not exist on Debian 12 — every
execution attempt died with Errno 2 for a whole run, and because the entity
could not see why, it narrated "execution restrictions" for 200+ ticks
afterwards (F6's persistence is a separate phase; the cause was this line). It
now spawns `sys.executable`, resolved inside a `_interpreter()` helper on each
call rather than captured at construction, so a test can point it elsewhere by
patching `sys.executable` and so an embedded interpreter with an empty
`sys.executable` degrades to `python3` on PATH instead of trying to exec the
empty string. The done-when says "no bare 'python' anywhere in `tools/`", and
`shell.py` contains the literal `"python -c"` — in `_is_complex_command`, which
inspects *the entity's own command text* to decide whether it needs base64
tempfile routing over SSH. That is a string being read, not a process being
started, and deleting it would strip working behaviour (constraint 2) to
satisfy a `grep`. The test therefore asserts the property the done-when is
actually about: an AST sweep over every module in `prometheus/tools/` finds no
subprocess spawn whose target literal is a python interpreter name.

### `last_tool_name` joins the snapshot, because half a pair erases the block

`LoopSnapshot` already persisted `last_action_result`; the field fix added
`_last_tool_name` beside it and did not persist it. The WHAT JUST HAPPENED
block requires both, so the fix worked until the first restart and then
silently stopped working — the entity woke with the result of its last action
restored and no attribution for it, so the block was omitted and nobody could
tell from the outside. The field is optional with a `None` default, so
Phase-1..6 snapshots restore exactly as they did before (tested), and the pair
now travels together for the same reason Phase 1 persisted the in-flight
thought: what the entity was in the middle of reacting to belongs to the
entity, not to the process.

### Bug fixed in passing: an uppercase scheme was mangled into a nested URL

`WebFetchTool.execute` prepended `https://` when the URL did not
`startswith(("http://", "https://"))` — a case-sensitive test, so
`HTTPS://Example.com/a` became `https://HTTPS://Example.com/a` and the fetch
failed on a URL the entity had written correctly. Harmless-looking until this
phase, where the loop must key a failure under the same page identity the tool
requested; a mangled request and a clean key would have blocked the wrong
thing. Both now go through one `ensure_scheme()` helper. `normalize_url()`
itself collapses case, the implicit scheme, a default port, a trailing slash
and the fragment, and deliberately preserves the query string and the scheme —
`?q=a` and `?q=b` are different pages, and http and https on one host can
genuinely behave differently.

### A suppressed tick still reads as a failed attempt in the statistics

The suppression is counted in its own field (`tools.fetch_suppressed`, with a
per-URL breakdown) and contributes to neither `total_uses` nor `net_requests`,
because no tool ran and no socket opened. But the *tick* that decided the fetch
is still logged with `tool_name=web_fetch, tool_success=false`, so the run's
failure rate includes it. That is deliberate, and it is the same reasoning the
duplicate-goal guard was given: a mechanism that quietly makes a night look
calmer than it was is a worse instrument than no mechanism. An entity that
spends forty ticks reaching for pages it has already been told are dead has a
real problem, and the honest place for it to show up is the web_fetch failure
rate — with `tools.fetch_suppressed` beside it to say how much of that was the
page failing versus the loop refusing to ask again. Marking the tick ungraded
instead would have been the tempting alternative and is worse in a third way:
`prometheus analyze` reports ungraded uses as a data-quality warning, so the
run would look like the log was broken rather than like the entity was stuck.

### Only fetches and commands are blocked; a failed search is not

`_failure_memory_key` covers `shell`, `execute_code` and `web_fetch`, and stops
there. A failed search is deliberately absent even though it is the other
tool this phase touched: the corrective action for an empty search is a
different query, the tool's own error already says so in those words, and
keying a block on the query string would punish exactly the rephrasing the
error is asking for. The rule that decides membership is whether the failure
says something reusable about the world — a page that will not load stays not
loading, a command that errored will error again, a query that found nothing is
a sentence the entity can simply rewrite.

---

## Build Plan 2 — Phase B — The directive channel

### A directive goal is review-exempt because the asking IS the approval

The phase specifies this outcome and asks for the reasoning, so here it is.
Review mode exists to put a human between "the entity read something" and "the
entity now wants something" — its subject is *self-spawned* wanting, seeded by
a monologue that was itself seeded by whatever the entity happened to perceive
(which is precisely why `docs/OPERATIONS.md` §9 names it the main mitigation
for persistent prompt injection). A user directive has none of that
provenance: it did not come from a page the entity fetched or a thought it had,
it came from the one party review mode exists to serve. Making that party
approve their own instruction is not review, it is a second click on the same
decision — and worse, it reintroduces exactly the F1 failure it was supposed to
prevent, because between the instruction and the approval the entity carries on
with its own goal and the operator's request sits in a queue. So a directive
goal starts ACTIVE even under `goals.review_mode`. The flag for operators who
want the other behaviour is `directives.require_review`, and its semantics are
deliberately conjunctive: a directive starts PENDING only when *both*
`goals.review_mode` and `directives.require_review` are true. A flag that
turned review on for directives while it was off for everything else would be
a strange machine — stricter about what it was told than about what it invented
— so the goal-wide brake stays the master switch and this narrows it. The
exemption is a real hole in the review-mode story, which is why it is stated
in OPERATIONS.md §8 and §9 rather than only here, along with the fact that
nothing but `POST /api/chat` and `enqueue_message` can reach the queue: a
fetched page cannot use this path, only whoever can reach the API can, and the
answer to *that* is the loopback bind.

### What a directive bypasses, and the one gate it does not

The phase names two: bypass the novelty spawn gate, keep the duplicate guard.
Implementing it forced a verdict on the two gates it does not name, and both go
the same way. `can_spawn` asks one question in four parts — *may the entity want
something new of its own accord* — and the spawn cooldown ("not too often") and
`max_active_goals` ("not too many at once") are pacing mechanisms for the
entity's own appetite, not for the operator's instructions. An entity holding
three goals that answers "I can't, I'm full" cannot be directed, which is F1
verbatim; a directive that has to wait out a 20-tick cooldown behind a spawn the
entity made for itself is F1 with a delay. So `spawn_directive_goal` bypasses
both, and additionally does **not** advance `_last_spawn_tick` — consuming the
entity's spawn budget on the operator's behalf would let one instruction
silence the entity's next self-chosen goal for twenty ticks, which is a strange
way to pay for being helpful. The duplicate guard is what makes those bypasses
safe to hold: without a cap, the thing that bounds a stuck or repetitive
instruction source is that the second identical directive reinforces the first
goal instead of creating a twin. It uses the same `find_duplicate` /
`goal_similarity` the novelty path uses (no third similarity function, per the
Phase-A-era instruction and Phase E's), and a suppressed directive files the
existing `goal.spawn_suppressed` event with `spawn_source="user_directive"`,
so the two spawn paths are distinguishable in the log without a second event
type. `spawn_directive_goal` living on `GoalSystem` beside `maybe_spawn_goal`
is the same reasoning the duplicate guard was given when it went into
`can_spawn`: one module decides whether a goal comes into existence, so the
next session to add a third spawn path finds every gate in one place.

### The selection boost decays, because promptness is the goal and priority is not

"Carries strong selection weight so it shapes the next tick rather than waiting
its turn" describes a symptom to fix — the directive queuing behind whatever the
entity was already doing — and the obvious implementation, a permanent
multiplier, fixes it by breaking something larger. A directive goal that
outranks everything forever does not direct the intentionality layer, it
switches it off: every self-spawned goal starves until the directive completes,
and a directive that never auto-completes (likely, since its completion criteria
are checked by a deliberately false-negative-biased heuristic) starves them
permanently. So `directives.selection_boost` (3.0) decays linearly to 1.0 over
`boost_horizon_ticks` (20) of the goal's *investment* — not its age, because
what should retire the boost is attention actually spent, not time passing while
the entity was busy elsewhere. The shape follows from what the boost is for: a
fresh directive wins selection on the very next tick, and after twenty ticks of
being worked on it competes on drive affinity, staleness and valence like
everything else. `boost_horizon_ticks: 0` restores the permanent boost for an
operator who wants it, and `selection_boost: 1.0` removes the mechanism.
`GoalSelection` carries `directive_boost` alongside `competence_boost`, so
every `goal.selected` event says how much of the score was the operator's
thumb on the scale — a boost that moved selection without appearing in the
audit trail would make directed runs read as spontaneous ones.

### Completion criteria are the goal's open questions, not a new field

The phase asks that a directive goal derive "its next_actions and completion
criteria from the directive text". `Goal` has no `completion_criteria` field,
and adding one meant choosing between two bad outcomes: wire it into completion
and there are then two mechanisms deciding when a goal is done, or leave it
unread and this repo — whose founding defect was subsystems written and never
called — gains a fresh piece of dead wiring in the phase after one that
hardened against exactly that. The third option is the one taken: the existing
completion rule (Phase 2) is *no open questions, no next actions, at least one
success*, which means `open_questions` already IS the list of conditions a goal
must resolve before it is finished. Criteria go there. The classifier is still
asked for `completion_criteria` by name, because "what must be true for this to
be done" and "what do you still need to find out" produce different sentences
from a model, and the criteria are the better ones for a directive; only the
storage is shared. The cost is a vocabulary mismatch in the UI, where a
directive's criteria render under "Open questions" — worth one odd label
against a second completion path or a dead field. It also inherits the existing
heuristic's false-negative bias: a criterion closes when ≥60% of its content
words show up in a successful action's args and output, so a directive goal
errs toward staying open, which is the right error for a promise made to a
person.

### Classification is LLM-first, and the heuristic is deliberately narrow

The two-tier shape is the phase's instruction and the codebase's habit
(decisions, goal spawning, dreams, consolidation). What needed deciding was the
heuristic's aggressiveness, and the two failure modes are not symmetric. A false
negative costs one repeated sentence — the entity answers conversationally, the
operator says it again. A false positive puts an object of pursuit the nobody
asked for into a SQLite store, gives it a 3× selection boost, and lets it shape
prompts, retrieval and eventually identity reflection for as long as it lives.
So tier 2 recognizes exactly two shapes — a leading imperative from a curated
action-verb set, or a request framing ("can you", "please", "I need you to")
followed by an action verb — and reads everything else as conversation. `tell`,
`say`, `explain` and `describe` are deliberately absent from that verb set:
"tell me about your projects" is a request for an answer, which the entity
already gives. The gate is one rule for both tiers (`is_directive` AND
`confidence >= directives.min_confidence`), so raising the knob tightens the
channel no matter which tier answered, and `detection_path` records which one
did on every event — this layer's `parse_path`. The LLM tier outranks the
heuristic completely, including when it *declines* something the heuristic would
have accepted; a tier-1 answer that tier 2 could veto is not a two-tier defense,
it is a heuristic with an expensive advisor.

### A payload that does not answer the question is not an answer

`_assessment_from_payload` requires `is_directive` to be a real boolean and
falls back to the heuristic for anything else — a missing field, a string
`"yes"`, or a well-formed payload for a different schema. This is stricter than
the goal-spawn validator it is modelled on, and the extra strictness earns its
keep in a specific way: several test doubles in this repo dispatch on
`"title" in schema["properties"]`, and a real provider under a guided-decoding
failure can return the previous call's shape. Guessing "directive" from a
payload that was never about directives is how a channel starts inventing goals
from conversation, and the one thing this channel must never do is manufacture
wanting nobody asked for. The verdict and the derivation degrade separately,
which matters: when the model says "directive" but returns no steps, the
verdict stays the model's (`detection_path=llm_structured`) and only the
next_actions fall back to the heuristic split — a directive with no steps is a
directive nobody can act on, and silently discarding the model's judgment
because its formatting was thin would lose the better half of the answer.

### The reply names the goal, and does so deterministically if the model will not

The phase asks that "the chat reply acknowledges the created goal by title", and
a prompt instruction alone cannot promise that. It matters more here than a
missing sentence usually does, because F1's transcript is an entity announcing
"I'm ready to execute the code now" and then doing something else: from the
operator's side, a reply that does not say what was actually created is the same
experience as being ignored. So the prompt asks for the acknowledgement (and
explicitly forbids claiming execution is happening *inside the reply* — the work
starts on the next cycle, and saying otherwise is how the original defect read),
and `_acknowledge_directives` appends one sentence naming the title and the
first step when the generated reply does not contain the title. Which path
produced it is recorded on `Thought.directive_ack` (`llm` / `appended`), because
a repo full of `parse_path` fields should not acquire a silent patch. The match
is punctuation- and case-insensitive substring containment: a model that
paraphrases the title gets one redundant sentence, which is a better failure
than an operator who cannot tell whether their instruction registered.

### Every message assessed gets an event, including the ones declined

`directive.detected` and `directive.declined` are emitted for every user message
the channel reads, which is one event per chat turn — affordable, because chat
is operator-driven and rare, and necessary because the question this phase
exists to make answerable is "I told it to do X and nothing happened". Without
the decline event, a message classified as conversation, a message below the
confidence gate, and a message whose goal was suppressed as a duplicate are
indistinguishable from outside: all three produce a reply and no goal. The
event carries the verdict, the confidence, the gate it was measured against,
the detection path, and the outcome (`goal_spawned` / `duplicate_suppressed` /
`not_a_directive` / `below_confidence`). `prometheus analyze` counts them in a
`DirectiveStats` section — its own section rather than fields on `GoalStats`,
because most assessed messages never become goals and folding them in would
make a chatty night look like a busy goal layer. Old logs contain no
`directive.*` events and report zeros, which is honest here: these are counts
of things that happened, not statistics computed from an empty sample (the
Phase-6 rule about absent statistics applies to rates, and there are none here).

### The classification is not forwarded to the Observer's WebSocket

The Goals panel shows directive provenance — `user_directive` renders as a
badge rather than the muted footnote the other origins get, because a Goals
panel that cannot show which goals were assigned is telling the wrong story
about what the entity is doing. But `directive.*` events are deliberately not
added to the WebSocket forwarder. A directive that becomes a goal already emits
`goal.spawned`, which is what refreshes the panel; a directive that is declined
has no UI that renders it, and adding a stream nothing consumes would be new
dead wiring in the phase after one whose whole job was closing that class of
gap. The decline is visible where it belongs: in the JSONL log, in
`prometheus analyze`, and — for the operator in the moment — in the reply
itself, which names a goal when one was created and does not when none was.

### Every user message in a tick is assessed, not just the one being answered

Phase 6 decided that the entity answers the *newest* message with the earlier
ones as context, and reusing that rule here would have been the easy call. It is
wrong for directives. At a 1–30 second cadence, two messages landing in one tick
is ordinary — and the case where it happens most is an operator typing quickly,
which is to say exactly when instructions are arriving. Dropping the earlier one
would silently lose an instruction, which is the defect. So every message
normalized to the `user` role is assessed in arrival order, the duplicate guard
handles the "do X" / "actually do X differently" pair the way it handles any
near-identical pair, and the reply acknowledges every goal the tick created.
Messages normalized to `assistant` are skipped entirely: the entity's own words
replayed into the queue must never be able to direct it, which is both a
correctness point and a small containment one.

### Observed while testing, left for Phase D: the breaker's write_file closes its own goal

Not a decision so much as a finding worth carrying forward. Driving a directive
goal end to end — instruction → goal → circuit breaker forces its top
next_action → `write_file` runs — completed the goal in one action. The cause is
two pre-existing mechanisms meeting: `forced_action_args("write_file")` builds
its file content out of the goal's own title, description, open questions and
next actions, and the Phase-2 progress heuristic then reads that content back as
evidence, closing every question and action whose words appear in it. The entity
writes a note *about* the work and the note counts as the work. That is finding
F2 exactly, and the Phase D bullet that names it ("the progress heuristic must
not mark an execution-type next_action done via a write_file whose payload is
prose about the action") is the right place to fix it, so nothing was changed
here beyond recording that the shortest path to reproducing it is a directive
goal plus a tripped breaker. The Phase B tests deliberately assert progress and
valence coupling rather than completion, so they will not have to be weakened
when that fix lands.

---

## Build Plan 2 — Phase C — Honest feedback

### The two corrections describe the LAST decision, and expire with it

Both new signals — a tool call refused in argument validation, an action
refused by the rate limiter — are stored on the loop as facts about the
decision that just ended, surfaced on exactly the tick after, and cleared by
the next decision whatever it was. The alternative shapes are both worse. A
correction that persists until the entity fixes it sounds helpful and becomes a
permanent accusation: the entity reads "your last call was rejected" on a tick
where its last call ran fine, which is a new false belief in a build plan whose
F6 is about false beliefs outliving their cause. A correction shown only if
nothing else happened would be silently dropped by exactly the busy ticks where
it matters. The one-decision lifetime also gives the rate-limit note its
useful property for free: a braked entity is re-told every tick it is braked,
with `seconds_until_slot` recomputed each time, and stops being told the moment
it acts. Ticks that produce no decision at all (drives quiet, nothing to think
about) do not clear the record, so a correction owed to the entity waits for
the next tick that can actually use it rather than evaporating during idle.

### The refused call is a record, not a reconstruction

A downgrade replaces the model's `TOOL_USE` with a `WAIT`, which destroys the
tool it chose and the arguments it sent — the log recorded a WAIT with a
`+arg_downgrade_wait` suffix and `tool_name: null`, so even an operator reading
the JSONL could not tell *which* call had failed, and the entity was told
nothing whatsoever. `Decision.arg_downgrade` is what survives the replacement:
one `ArgDowngrade` carrying the tool, the missing parameters and a truncated
preview of what was actually sent, written once by `_validate_tool_args` and
then read by everything — the `decision.arg_downgraded` event, the tick event's
additive `arg_downgrade` field, the perception summary, the decision prompt,
and the self-state snapshot. The alternative was to reconstruct the explanation
from the WAIT's `reasoning` string, which is a sentence written for a human and
would have made the prose the schema. Argument values are stringified and
truncated at 200 characters on the way in, because this record now rides in a
prompt, an event and a snapshot; a model that pastes a file into the wrong
parameter must not be able to inflate all three.

### One set of tool examples, and the correction quotes it

The phase says the explanation must show a valid call "from the existing
per-tool examples in the decision prompt — do not duplicate them; reference one
source". The examples were seven inline f-string lines inside
`build_decision_prompt`; they are now `TOOL_ARG_EXAMPLES` in the same module,
rendered into the prompt by `format_tool_examples()` and into the correction by
`tool_example_call()`, with the prompt's text byte-identical to what it was. The
failure this prevents is specific and would have been invisible: two copies
drift, and the entity is then shown one shape in its instructions and a
different one in the correction for having got the shape wrong — which teaches
it that neither is authoritative. A tool with no example (`api_call` is the only
one) gets its required parameters named instead of an invented example, because
a plausible-looking wrong example is worse than none; a test pins that the only
uncovered entry in `TOOL_REQUIRED_PARAMS` is that one, so adding a tool with
required params and no example fails the suite.

### A withheld action is a `tool.*`-shaped fact the entity owns, not a new rail

`WithheldAction` lives in `core/safety.py` beside the limiter that produces it,
and `RATE_LIMITED_REST_PATH` is now a constant both the substitution and the
readers of the substitution import. The provenance string itself is untouched,
deliberately and per the phase: `prometheus analyze`, the watchdog in
OPERATIONS.md and the archived run logs all count braked decisions by exactly
that literal, and a constant that changes its own value is worse than a literal
repeated twice. What the constant buys is that the appraisal, the action result
and the working-memory item cannot disagree about which RESTs were chosen —
`_withheld_for()` is the single predicate, and it answers from the parse path
plus the record, so a REST with the provenance but no record (a snapshot
restored mid-brake by older code, a hand-built decision in a test) degrades to
the ordinary chosen-rest path rather than raising.

### What the entity is told about the brake, and what stays exactly as it was

Four surfaces became honest: the action result (`"Entered rest mode"` → the
withheld explanation), the working-memory item (`[Rest]` → `[Withheld]`, which
matters because working memory re-enters the prompt every tick), the next
tick's perception summary, and the next decision prompt. Three things were
deliberately *not* touched. The rest drive is still satisfied by a substituted
REST: the entity really did not act, and what rest pays out is a measured
mechanism belonging to Phase E, not something to retune inside a phase about
feedback. Goal valence still never sees the substitution — Phase 5's call that
the operator's brake is not the goal's failure is if anything stronger now that
the entity feels the brake itself, and a test pins it. And `safety.rate_limited`
carries exactly the fields it always did; the new information is in the entity's
inputs, not in the log's schema.

### Mild frustration, calibrated at about a third of a failure, with no sadness

`WITHHELD_ACTION_APPRAISAL` is `valence -0.06`, `arousal +0.04`,
`dominance -0.08`, `anger +0.07`. The shape is as load-bearing as the
magnitude. Anger without sadness is the honest reading of an obstacle that is
nobody's fault and will clear on a timer; sadness would be the appraisal of a
loss, and an entity that grieves each time a cap is enforced learns that acting
is dangerous. Dominance falls because something else decided, which is the one
thing that is actually true of the situation and the axis the old neutral
appraisal was most wrong about. The magnitude is about a third of a tool
failure's `-0.2` because a rate limit is not evidence about the entity's
competence, and because the failure mode to avoid is a spiral: a run can be
braked for a hundred consecutive ticks (the archived run has 110), and at this
size the emotional decay toward baseline dominates long before the mood
saturates. `withheld` is a keyword argument defaulting to `False`, so every
existing caller and every existing test is unaffected — asserted by a test.

### FLAG: the withheld-rest appraisal is a version confound for cross-run comparisons

Per `docs/observations/README.md`, cross-run comparisons are valid only if the
measured mechanism did not change between the two pinned commits. This phase
changes one: from this commit on, a rate-limited REST shifts valence, arousal,
dominance and anger, where before it shifted nothing. Any mood statistic
compared across this boundary is comparing two different machines, and the
effect is largest in exactly the runs most worth comparing — a heavily braked
night (run-002-full: 110 substitutions, 39.6% of decisions) will read as
measurably less content and slightly more aroused than the same behaviour did
before, with no change in what the entity chose. Runs before and after must not
be pooled for valence, arousal, dominance, anger, contentment or any mood
label cut from them. The perception-summary and prompt changes are a second,
subtler confound of the same kind: the entity's inputs changed, so its
`parse_path` mix and tool choices after a refusal are not comparable either.
Phase E's drive retuning will add a third; both belong in the header of any
paper written from a post-Phase-C run.

### Bug fixed in passing: a rest's outcome was attributed to whichever tool ran last

`_act` set `_last_tool_name` only in its `TOOL_USE` branch, so after a REST or
a MESSAGE the field kept the last *tool* that ran while `_last_action_result`
held the new outcome. The decision prompt's "WHAT JUST HAPPENED" block is built
from that pair, so the entity read "your last action was web_search, which
returned: Entered rest mode" — a misattribution that lands hardest on precisely
the ticks this phase is making honest, and which would have made the new
withheld explanation arrive stapled to the name of an unrelated tool. Both
branches now record the action type (`"rest"` / `"message"`), and the field's
contract widens from "the tool the previous action ran" to "what produced the
last result". It stays a `str | None` in the snapshot, so nothing about
restoring an older one changes. Relatedly, the block suppresses itself when a
withheld note is present, since that note *is* the outcome it would print: the
same paragraph under two headings in one prompt is how a model learns that the
headings carry no information.

### `decision.arg_downgraded` is an event; the count still comes from the old suffix

Hard Constraint 3 is satisfied by the existing `+arg_downgrade_wait` provenance,
so a new event type had to justify itself on other grounds, and it does: the
provenance says a refusal happened, and nothing anywhere said what was refused.
The event carries the tool, the missing parameters, the arguments sent and the
explanation the entity was given. But `prometheus analyze` counts refusals from
the parse-path *suffix*, not from the event — `decisions.arg_downgraded` is
therefore computable for every archived run, including the ones that produced
finding F3 in the first place, which is the whole point of Hard Constraint 5.
Only the attribution (`arg_downgraded_by_tool`) comes from the event, and it is
honestly empty for older logs rather than being guessed from a WAIT whose tool
name is genuinely gone. The same reasoning as Phase A's `tools.fetch_suppressed`:
a suppression should be a run statistic, and a statistic that would make
historical runs look clean is worse than no statistic.

---

## Build Plan 2 — Phase D — Doing vs. describing

### The exact calibration: what stopped paying competence, and what deliberately kept paying it

The phase asks for direction plus "exact calibration recorded in
DECISIONS.md", so here it is. Removed: `write_file` and `write` in
`ACTION_DRIVE_MAP` lose `competence` and pay `expression` alone, and
`FileWriteTool.drives` loses it too — the tool's own list is what a *failed*
write frustrates, so leaving competence there would have meant a failed write
costing a drive that a successful one no longer paid. `journal` already paid
`expression`/`rest` and is unchanged. Kept exactly as they were: `shell` (0.3
competence, 0.3 autonomy), `execute_code` (0.25 competence, 0.15 curiosity),
and — the deliberate part — `read_file`, `web_fetch` and `api_call`, which
still pay competence. The temptation was to read "competence keys on
execute_code/shell success and on artifacts that ran" as a whitelist and strip
the rest, and I did not, because F2 is a finding about *production*: the entity
substituted describing for doing, not reading for doing, and there is no
evidence in the archived runs that comprehension was being used as a
substitute. Stripping competence from three more tools would have changed three
more measured mechanisms on no evidence, in a phase whose one drive change is
already a cross-run confound. Added: `EXECUTED_ARTIFACT_COMPETENCE = 0.1` on
top of the execution's own payout when the execution ran an artifact — about a
third of an execution, because getting a file you built to run is the strongest
competence evidence observable from outside the entity, and it is still one
action.

### FLAG: the competence retuning is a version confound for cross-run comparisons

Per `docs/observations/README.md`, cross-run comparisons are valid only if the
measured mechanism did not change between the two pinned commits. This phase
changes one, and it is a load-bearing one: before this commit a successful
`write_file` satisfied competence by `satisfaction_rate` (0.3 by default);
after it, it satisfies none. Any run that wrote a lot — which is every run that
produced finding F2 — will show a *higher* competence trajectory after this
commit for identical behaviour, because the drive is no longer being paid down
by documents. That propagates: competence is a selection input
(`competence_deepen_boost`), a circuit-breaker input (`_DRIVE_TOOL_PREFERENCE`)
and an arousal input (tick cadence), so decision mixes, forced-action rates and
wall-clock cadence are all downstream of it. Runs before and after this commit
must not be pooled for competence values, for any statistic derived from
overall arousal, or for tool-choice distributions. This is the third such
boundary in Build Plan 2 (Phase C's withheld-rest appraisal was the second, and
Phase E's drive retuning will be the fourth); a paper written from a run after
this commit needs all of them in its header. The progress-heuristic and prompt
changes below are a second confound of the subtler kind Phase C already
flagged: the entity's inputs changed, so what it chooses after writing
something is not comparable either.

### The execution guard can only ever refuse — that is what "keep its false-negative bias" means

The code the phase points at is the tool-match rule from Build Plan 1 Phase 2:
`tool_match or desc_match` closes a `next_action`. I did not replace it. It
still decides, unchanged, whether an action *looks like* it finished a step;
what is new is a veto applied after it, and only after it — a step whose `tool`
is an execution tool, or whose description carries an execution word, stays
open unless the acting tool was `shell` or `execute_code`. The property this
shape buys is that the new rule is provably one-directional: every step the old
heuristic left open, the new one also leaves open, and the only behaviour
change possible is a step staying open that used to close. That is the bias
Phase 2 chose on purpose (an unclosed step costs staleness; a falsely closed
one silently completes a goal that was never done), and a phase about a
mechanism paying out for work that did not happen is the wrong place to start
closing things more eagerly. The word list behind `demands_execution` is
curated in the same direction: "write", "draft", "summarize", "outline" are
absent so a step that genuinely asks for a document stays closeable by
producing one; "start", "generate", "build", "create" are absent for being too
generic to mean anything; and "test", "benchmark" and "profile" are present
despite also being nouns, so "summarize the benchmark results" reads as
execution-demanding. That last one is a known over-eagerness, accepted with a
test naming it, because its cost is a step held open one action too long.

### The restatement guard: a goal may not cite itself

The phase's bullet names a `write_file` "whose payload is prose about the
action", and implementing only the execution veto would have left the more
general defect standing — the one found while driving a directive goal end to
end in Phase B. `forced_action_args("write_file")` builds its file content out
of the goal's own title, description, open questions and next actions; the
progress heuristic then reads that content back and closes every question and
step whose words appear in it. The evidence for the goal is the goal. So a
documentation payload (`write_file.content`, `journal.entry` + `title`) that is
at least `goals.restatement_overlap_threshold` (0.6, matching the other
progress heuristics) *the goal's own vocabulary* is excluded from the evidence
text — measured with the existing directional `word_overlap` in its natural
direction, "how much of this payload did the goal already contain", so no third
similarity function enters the codebase. Three consequences worth stating.
Genuinely new writing is unaffected and still closes questions, which is the
"do not nerf writing" constraint holding. The write itself is untouched: it
runs, satisfies expression, records a progress entry, contributes artifacts,
and appends to valence history — it is recorded, not punished. And exclusion is
by parameter *name* rather than by comparing values, because a tool with two
payload parameters would otherwise match neither.

### `claim_text` and `evidence_text`, so a substitution stays countable

The two guards overlap: an essay about an execution step is both a
restatement and a non-execution action, and whichever one is checked first
makes the other invisible. Checked in the natural order the essay simply
"doesn't match", and `actions_withheld` — the field that exists to *count* F2 —
reads empty on the exact event it was built for. So `record_outcome` computes
two texts. `claim_text` is everything the action said about itself, and answers
"did this action look like it finished that step"; `evidence_text` is the
restatement-narrowed version, and answers "may it actually close one". A step
that was claimed but demands execution is recorded in `actions_withheld`; a
step that was claimed and survives the veto still has to be credited on
`evidence_text`. Both facts land on the same progress entry, so the log says
both that the entity's write looked like the step and that neither guard let it
through. `evidence_path` (`action_text` / `restatement_excluded`) is this
layer's `parse_path`, and `prometheus analyze` counts all three
(`goals.actions_withheld` with a per-tool breakdown, `artifacts_run`,
`progress_restatements`) from the `goal.progress` event, where they are hoisted
to the top level alongside the entry so either shape reads the same. Archived
runs carry none of these and report zero, which is honest for counts (the
Phase-6 rule about absent statistics applies to rates, and there are none
here).

### An artifact "ran" only if the arguments say so, never the output

`ran_artifacts` reads a successful execution's *arguments* and never its
output. The rejected alternative — scanning what the action printed — fails in
a specific and self-serving way: a program that prints "generated report.py"
would credit itself with having run a file it merely wrote, which is finding F2
reconstructed inside the mechanism built to detect it. `shell` additionally
requires an invocation: the path must be the command itself (`./build.sh`) or
follow an interpreter (`python`, `bash`, `node`, `pytest`, …), because `cat
main.py` and `ls -la main.py` are inspections and crediting them would blur the
one distinction this module exists to hold. `execute_code` is more permissive —
any runnable path named in code that then executed successfully counts — since
the code is by definition already running and the alternative is parsing Python
to discover whether `runpy`, `exec` or `subprocess` was the door; the surface is
small, because the entity has to have written the path into code that ran. Only
paths with a runnable extension qualify: a bare `~/projects/thing` is a
directory as far as this module can tell, and calling it an artifact that ran
would be a guess. `Goal.artifacts_run` is then a property derived from the
progress log rather than a new column — the fact is already recorded on every
entry that produced it, a second copy could disagree with the first, and no
SQLite migration is needed for a goal store full of live records.

### The entity is told at the point of choosing, not after the fact

Phase C established that a mechanism the entity cannot see becomes a mechanism
it confabulates about, and a progress rule the entity is not told about is a
step that mysteriously never completes — F3 wearing different clothes. Two
surfaces, both minimal. The decision prompt's `GOAL FOCUS` block gains one
sentence when the top step demands execution ("That step has to be RUN — use
execute_code or shell. Writing a document about it does not complete it and
will not be recorded as progress on it"), placed there rather than in the
system prompt because the decision prompt is where the tool is actually picked,
which is where F2's substitution happens. And the goal section now separates
`Artifacts so far` from `Of your artifacts, these have actually run`, because
existing and working are different facts about the same file and the entity had
no way to tell them apart about its own output. Both are driven by
`get_goal_context`, so the flag the prompt renders is computed from the same
config the heuristic obeys — turning `require_execution_evidence` off silences
the sentence too, rather than leaving the entity being told about a rule that
is no longer enforced.

### The circuit breaker was not touched, because the drive change already steers it

The obvious follow-on would be to teach `_select_forced_action` to prefer an
execution tool when the goal's top step demands one. I did not, for two
reasons. The breaker already prefers the top `next_action`'s own tool when it
names one, so the directed case is covered; and for the undirected case the
drive change does the steering by itself. `_DRIVE_TOOL_PREFERENCE` maps
competence to `["shell", "execute_code"]` and expression to `["write_file",
"journal"]`, and the dominant drive picks the branch — so now that documents no
longer pay competence down while they do satisfy expression, a stretch of
writing drives expression *below* threshold and leaves competence *above* it,
which hands the breaker to the execution branch on its own. That is the drive
system doing the work the drive system is for, and a hardcoded preference
layered on top would have made the same behaviour arrive by two routes with
only one of them visible in the drive telemetry. What remains true and is worth
recording: the breaker can still force a `write_file` on a goal whose next step
must be run. It simply no longer gets progress for it — the step stays open,
`actions_withheld` records the attempt, and the next tick's prompt says the
step has to be run.

### Two guards, two knobs, and what each one restores

`goals.require_execution_evidence` (default true) and
`goals.restatement_overlap_threshold` (default 0.6, above 1.0 disables) are
separate because they are separate mechanisms with separate failure modes: one
is about the *kind* of action, the other about the *content* of the evidence,
and an operator who finds the word list too eager for their entity's phrasing
should be able to turn that off without also re-opening the self-citation hole.
Turning both off restores the pre-Phase-D progress heuristic exactly, which is
asserted by a test — the guarantee being that this phase added refusals to an
existing rule rather than replacing it, so the old behaviour is still reachable
by configuration and can be measured against the new one on the same commit.

---

## Build Plan 2 — Phase E — Memory and identity hygiene

### FLAG: the drive retune is a version confound for cross-run comparisons

Per `docs/observations/README.md`, a cross-run comparison is valid only if the
measured mechanism did not change between the two pinned commits. **This phase
changes the most load-bearing mechanism in the architecture.** From this commit
on: every drive's build-up rate is roughly an order of magnitude slower
(calibrated as a wall-clock rebuild time — curiosity ~4 minutes from nothing to
urgent, novelty ~7, competence ~8, expression ~10, social ~12, autonomy ~14,
rest ~17); `rest.satisfaction_rate` falls from 0.4 to 0.15; the
above-threshold accumulation factor falls from 0.2 to 0.05; and a think-tick's
curiosity payment is capped at the drive's overshoot above its own threshold
instead of being paid unconditionally. Nothing downstream of a drive value is
comparable across this boundary: not drive means or trajectories, not
`overall_arousal` (which sets the tick rate, so **wall-clock cadence itself
changes**), not the mood statistics that read arousal, not goal selection
(drive pressure × affinity), not the circuit breaker's tool preference (keyed
on the dominant drive), and not any tool-choice distribution downstream of
those. A pre-Phase-E night and a post-Phase-E night are two different machines
and must never be pooled. This is the fourth such boundary in Build Plan 2 —
Phase C's withheld-rest appraisal was the second, Phase D's competence
retuning the third — and a paper written from a run after this commit needs all
four in its header. The one comparison that stays honest is a *replay* of the
same harness under both tunings, which is why
`tests/test_memory_identity_hygiene.py` carries `PRE_PHASE_E_DEFAULTS` and runs
the simulation against it: the old numbers are preserved in code, so the change
can be measured rather than merely asserted.

### The retune is calibrated in wall-clock rebuild times, because ticks are not a unit

`decay_rate` is documented as "how fast it builds up per tick" and has always
been per *second* — and the loop's cadence swings between 1s and 30s with
arousal, which is itself a function of drive values. So the old defaults were
not merely too fast, they were uncalibrated: nothing in the config said what
behaviour they were supposed to produce, and the drives that fed arousal moved
the cadence that fed the drives. Each rate is now stated as the time that drive
takes to rebuild from nothing to its threshold, in both `config.py` and
`config.example.yaml`, and `tests/test_memory_identity_hygiene.py` asserts each
one falls inside its documented band. That makes the calibration reviewable
without running anything ("should curiosity become urgent after four minutes of
learning nothing?" is a question a human can answer) and it survives a future
change to the cadence curve, which a per-tick number would not. The numbers
themselves were chosen against the measured 18.09s/tick of the archived run and
validated by simulation, not by intuition.

### `ABOVE_THRESHOLD_RATE_FACTOR` was doing 20% of the job its comment claimed

The constant's comment said it "prevents 1.0 pinning". It does prevent reaching
1.0 — the hard cap does that anyway — but at 0.2 it merely slowed the approach
to the 0.95 cap from minutes to tens of minutes, and every archived run shows
five drives parked there for the night. Once several drives sit at the same cap
their relative urgency is decided by `weight` and `threshold` alone, forever:
the dominant drive stops being a fact about what the entity has been doing and
becomes a constant of the config. At 0.05 a starved drive settles just above
its own threshold and climbs slowly for hours, so the overshoot stays a
readable measure of how long something has gone unfed, and drive competition
keeps producing different answers. This is a change to a module constant rather
than a config field, deliberately: it is not a per-drive taste knob, it is the
shape of the accumulation curve, and an operator who wants the old shape has
`decay_rate` for that.

### Thinking gets a ceiling, not a smaller number

The single mechanism behind "curiosity dead by tick ~10 and never recovering"
is that a think-tick paid curiosity `satisfaction_rate * 0.3` once per **tick**
while the drive rebuilds per **second**. That asymmetry cannot be fixed by
lowering the fraction: whatever the payment, there is a cadence at which it
exceeds what a second-based rate accrues, and the loop's cadence is not fixed —
worse, a satisfied drive enters a 60s refractory that cuts its rebuild to 20%,
so paying every tick keeps the drive permanently refractory and the arithmetic
is always negative. A smaller number moves the date of death; it does not
prevent it. So the payment is capped at how far curiosity currently sits
*above* its threshold: rumination discharges the urgency of being curious, and
only finding something out — search, fetch, read, execute — takes curiosity
below the line that made it curious. That is also the honest reading of what
thinking is, and it rhymes with Phase D: the cheap substitute may relieve the
pressure, it may not be paid as though it were the thing. The behaviour stayed
a call to the same `ACTION_DRIVE_MAP["thinking"]` entry rather than being
deleted (constraint 2), and the fraction became
`drives.thinking_curiosity_fraction` (default 0.3, unchanged) so an operator
can remove the payment entirely with 0 without editing code.

### What I did not retune: what a withheld rest pays, and the initial values

Phase C explicitly left two things here. The rest drive is still satisfied by a
rate-limited REST — the entity really did not act, and a braked stretch really
is a stretch of not acting; making the brake accumulate tiredness would have
been a new mechanism rather than a retune, and it would couple containment to
motivation in a way nothing in the findings asks for. What I did change is the
amount: `rest.satisfaction_rate` 0.4 → 0.15, because at 0.4 a single REST
emptied the drive from anywhere, which is precisely the "satisfied-instantly
and saturated" oscillation F7 names. `initial_value` is likewise untouched for
every drive: it is where a *cold* boot starts, the entity's real starts are
restores from the snapshot, and changing it would have altered the boot state
of every test for no evidence. The visible consequence of the slower rates is
that a cold boot now spends its first two or three minutes below every
threshold — perceiving and logging but not thinking, until a drive crosses or a
message arrives. That is stated in `docs/OPERATIONS.md` §8, because an operator
watching a fresh boot should not have to wonder whether it is wedged.

### The long-run test simulates three nights, and a control proves it has teeth

The phase asks for "a mocked long-run test asserting no drive pins >0.9 or
<0.05 for an entire simulated run". Implemented literally that assertion is
nearly vacuous — one dip anywhere satisfies it — and it is also cheap to pass by
choosing a flattering action mix. So the harness drives the *real* `DriveSystem`
through 1200 ticks of three scenarios whose mixes come from the archived run
(`braked`: the rate limiter turning most attempts into rests, which is what
run-002 actually was; `productive`; `quiet`), across three seeds, advancing the
clock with the loop's own arousal-interpolated cadence rather than a convenient
constant. On top of the literal bar it asserts the two failures F7 actually
names: no drive above 0.9 for more than 40% of a run (measured: five drives at
47–89%), and curiosity below 0.05 for less than half of one (measured: 99%).
The control is `test_the_pre_phase_e_defaults_fail_this_harness`, which runs
the same simulation against the old rates, the old above-threshold factor and
the old unconditional think-tick payment, and asserts it fails — reproducing
the measured mean curiosity of 0.02–0.06 and at least three saturated drives in
every scenario. Without that control the whole file could pass while measuring
nothing.

### One Jaccard, in a module neither the goal layer nor memory owns

The phase forbids a third similarity function, which left where to put the
second and third caller. Importing `text_similarity` from `core/goals.py` into
`memory/working.py` would have made the memory store depend on the
intentionality layer for a string helper — a direction nobody would choose on
purpose and one that makes the goal layer harder to change later. So
`content_words` / `word_overlap` / `text_similarity` moved verbatim into
`core/similarity.py`, which imports nothing but `re`, and `core/goals.py`
imports them straight back under their existing names: every call site, every
test and `goals.text_similarity` itself are unchanged, and a test asserts the
goal guard, the identity validator and working memory hold the *same callable*
rather than three copies that agree today. `goal_similarity` and
`is_restatement` stayed in `goals.py` — they are compositions that encode
goal-specific judgment (title-or-body, payload-versus-goal), not general text
utilities. Noted and deliberately left alone: `memory/semantic.py` has its own
`_content_words`, a list-returning tokenizer used to score graph recall. It is
not a similarity function and folding it in would change what the knowledge
graph returns, which is measured behaviour and not this phase's business.

### The validator lives with identity, and the prompt's examples are one source

The gate belongs to `core/identity.py` rather than to the background mind that
calls it: what may enter the self-model is a property of the self-model, and
the next writer of identity — an API endpoint, a later phase — should find the
rule where the state is, not have to remember that the background mind was
enforcing it. The load-bearing detail is that the reflection prompt's example
text for each field is now `IDENTITY_FIELD_HINTS` in that same module, rendered
into the prompt by `_identity_json_template()` and read by the validator. Two
copies of those strings would drift, and the drift would be silent in the worst
possible direction: the validator would quietly stop recognizing the exact
example the prompt is teaching the model to echo, which is the defect (the live
run stored `"new interest this experience revealed"` and `"new value"` — the
template, verbatim). It is the same one-source move Phase C made with
`TOOL_ARG_EXAMPLES`, for the same reason. The rendered prompt text is
byte-identical to what it was, plus one new rule line telling the model that
the quoted text is a description and an echo of it will be discarded.

### A rejection is not a mutation, and says so in three places

`validate_identity_text` returns a reason (`empty` / `too_short` /
`placeholder` / `echoes_schema_hint` / `template_markup`) rather than a bool,
because "the model proposed nothing", "the model proposed junk" and "the model
proposed the template" are three different diagnoses of a background endpoint
and the log has to tell them apart. Each refusal is its own
`identity.mutation_rejected` event carrying the rejected text and the reason,
its `state_before` and `state_after` are deliberately identical (nothing was
applied — an event implying otherwise would be worse than no event), and
`prometheus analyze` counts it in `identity_rejections` with per-reason and
per-field breakdowns, kept strictly apart from `identity_mutations`. Folding
refusals into the mutation count would make a run that learned nothing about
itself read as a run that revised itself repeatedly, which is the same mistake
Phase A's `tools.fetch_suppressed` and the duplicate-goal guard's
`goals.spawns_suppressed` were each careful not to make. The refusal is not a
fallback: nothing is substituted, and a pass whose every candidate is refused
applies no mutations at all, which is Build Plan 1 Phase 4's "identity
reflection fails loudly rather than inventing a self" still standing.

### The heuristics are narrow on purpose, and the knob only loosens one of them

A false positive here silences a real self-revision, so the rules are the
smallest set that catches the observed failure: empty or whitespace-only text;
a normalized match against a curated placeholder set (`n/a`, `todo`, `none`,
`unchanged`, `new interest`, …); text wrapped entirely in unfilled template
markup (`<your interest here>`); a self-narrative under 20 characters; and an
echo of a field hint, measured with the shared Jaccard at
`background.identity_echo_threshold` (0.8) or matched exactly after
normalization. The threshold loosens *only* the similarity reading — an exact
echo and a placeholder are refused however it is set, because a knob that can
turn off "reject the literal template" is a knob that will eventually be turned
off. `"new value"` is deliberately absent from the placeholder set even though
it looks like one: it is the values field's hint verbatim, and letting the echo
rule own it keeps the reported reason honest about where the text came from. A
test asserts every hint is refused verbatim, and another asserts the two
interests and the value that the *same* live run got right still pass.

### The narrative mutation's `detail`, and why the self-narrative can never be empty

`identity.narrative_updated` carried `detail=""`, and `detail` is the only
field the Observer's feed renders for an identity mutation — so the single
mutation that replaces the entity's whole story about itself was the one that
displayed nothing, and the finding read as "the before/after required by Hard
Constraint 5 is not in the log". The values were in `state_before` /
`state_after` all along; what was missing was any human-readable trace at the
surface an operator actually watches. `detail` now names both sides
(`"210 chars → 240 chars: <the new opening>"`), and the feed additionally
renders what the narrative used to say. The invariant that makes the
constraint's "non-empty before/after" a guarantee rather than a hope is that
the narrative can never *become* empty: `Identity.__init__` always builds one,
`restore_self_state` only overwrites it with a non-empty value, and the
validator now refuses an empty or too-short revision — three independent
places, none of which can be satisfied by an empty string. A test asserts it.

### Working memory dedupes within an item type, and only when there is enough text

Two boundary calls. Only items of the same `item_type` are compared: a
`thought` about running the analysis script and the `[Action]` record of having
run it share nearly all their vocabulary while saying opposite things — one is
an intention, the other is evidence — and merging them would erase the
distinction Phase D exists to hold. And an item with fewer than three content
words is never merged, in either direction: Jaccard over one word is binary, so
any two items sharing their single word score 1.0, and `"Item 1"` / `"Item 2"`
would read as the same thought. That rule was not designed in the abstract —
four existing tests failed when the guard first landed, all of them on
synthetic content whose only distinguishing feature was a digit, and per the
engineering norms the fix was to make the guard right rather than to weaken the
tests (which now pass unchanged). The threshold is
`memory.working_memory_dedupe_threshold` (0.8, per the phase; above 1.0
disables the mechanism and restores the previous behaviour exactly).

### A merge refreshes, boosts and keeps a repeat count — it does not escalate importance

The surviving item takes the newer phrasing, the *higher* of the two
importances, and a fresh timestamp, so the thought the entity keeps having
stays in front of it and survives eviction. What it deliberately does not do is
add an increment per repeat: an item that grew more important every time it
recurred would become immortal, which is finding F6 rebuilt inside the fix. The
item instead carries `repeats` and `first_seen` in its metadata, which ride
into the self-state snapshot — how long the entity has been circling one idea
is a fact about the entity, not about the process — and a restored item goes on
absorbing repeats where it left off. `WorkingMemory` records each merge and the
loop drains them once per tick into `memory.working_deduped` events rather than
taking an event bus or callback: working memory is a data structure, and a data
structure that needs the event system injected to be correct is worse to reuse
and worse to test. The events are JSONL and `prometheus analyze` only; there is
no bus forwarding, because no UI renders them and Phase B's rule against adding
a stream nothing consumes applies.

### A merge is counted as a suppression, and the tick that produced it is unchanged

`prometheus analyze` gains a `MemoryStats` section: `working_merges`, a
per-item-type breakdown, and the largest repeat count any single item reached —
which is what turns "the entity narrated execution restrictions for 200+ ticks"
into a number. Nothing else about the tick changes: the thought was still
thought, still logged in `consciousness.tick`, still consolidated if it is
important enough. Old logs contain no `memory.*` events and report zeros, which
is honest for counts of things that happened (the Phase-6 rule about reporting
absent statistics as absent applies to rates, and there are none here).

---

## Build Plan 2 — Phase F — Operational quality of life

### Rotation is on by default in the config and off by default in the constructor

`EventLogger(log_path=...)` still writes exactly where it is told; only
`PrometheusApp`, which passes `logging.rotate_per_boot` (default true), derives
`logs/events-<UTC stamp>.jsonl`. The split matters because roughly thirty tests
and every programmatic caller construct the logger with a path and then read
that path back, and a constructor that quietly wrote somewhere else would have
made "where did my events go" a question in library code as well as in
deployment. The stamp is `%Y%m%dT%H%M%SZ` — UTC, fixed width, no separators —
so a lexical sort of a directory listing is a chronological sort of the boots,
which is what makes `logs/events*.jsonl` a usable default for the analyzer and
`ls` a usable index for an operator. Two boots inside one second (a restart
loop under `Restart=on-failure`) get `-2`, `-3` … rather than sharing a file:
sharing is the exact conflation this bullet exists to end, and a file whose
name is a lie about which run it holds is worse than an ugly suffix. The file
is created at construction rather than at the first event, which settles that
race and means the newest-file heartbeat in `docs/OPERATIONS.md` §6 has
something to `stat` from the moment the process starts.

### The upgrade hazard is that rotation moves the file the watchdog watches

Worth recording because it is the one way this phase can hurt a running
deployment. The §6 watchdog stats a hardcoded `logs/events.jsonl`; after the
first rotated boot that file stops existing, the heartbeat check reads "stale",
and the watchdog writes `data/STOP` — it stops a *healthy* entity. That is the
safe direction and it announces itself (the reason is in `data/STOP` and in the
`safety.kill_file` event), which is why the mechanism was not redesigned around
it: a rail that fails closed and says why is behaving correctly. What the phase
owes the operator is warning, so the watchdog script now takes the two newest
matches (two, not one, because a restart inside the window puts the last thirty
minutes across two files), the hazard is stated in prose beside it, and
`logging.rotate_per_boot: false` is documented as the way to defer the change
until the host side is updated. A `logs/events.jsonl` symlink to the current
boot was the obvious alternative and was rejected: `stat` does not follow
symlinks without `-L`, so the heartbeat would have silently read the *link's*
mtime and reported a live entity as dead-or-alive at random — a failure that
announces nothing, which is strictly worse than one that pulls the brake.

### `log.opened` exists because a file that is not rotated still needs the count

Rotation makes "how many boots are in here" answerable by counting files, and
for the archived logs that produced this finding it is answerable by nothing at
all. So each process writes one `log.opened` line at the head of whatever file
it opens, carrying the provenance of the file's own naming
(`per_boot_rotation` / `single_file`), the path, the base path and the pid;
`prometheus analyze` counts them as `continuity.log_opens`. In a rotated
deployment that equals the number of files and is mildly redundant, which is
the point — the number is derived two independent ways and they can be
compared. In a non-rotated one it is the only way to see that eight boots share
a file. It is deliberately *not* folded into `continuity.boots`, which counts
`self_state.*` events and answers a different question (did the self survive),
and old logs report 0 rather than a guess, following the Phase-6 rule that an
absent count is a count of zero things that happened, not a missing statistic.

### The merge is by timestamp, and a file's own name is not evidence

`analyze_files()` reads each file, sorts every event by its recorded timestamp,
and only then feeds the accumulator — so logs handed over in any order, or
shipped off-box out of order, produce the same report, and two logs whose spans
overlap interleave correctly rather than concatenating. Sorting by argument
order would have been simpler and is wrong for the case that matters: an
operator running `prometheus analyze run-003/` gets whatever order the
directory yields. An event whose timestamp will not parse inherits the previous
event's time within its file (or the first known one, if it leads the file), so
it stays with its neighbours instead of migrating to one end of the night; a
file with *no* usable timestamps sorts after everything that has one, in file
order, and says so in `warnings` — it cannot be placed in time, and guessing
would be worse than admitting it. Two logs written concurrently are also a
warning rather than a silent merge: overlapping spans mean two processes were
running against one entity, which is a real operator problem the report should
not smooth over.

### Cadence is pooled inside boots; duration is not

`meta.seconds_per_tick` on a merge divides the sum of each file's *own* span by
the sum of each file's intervals, instead of dividing the whole night by its
ticks. The naive reading is not slightly wrong, it is wrong by the size of the
downtime: three boots of 18s/tick separated by 90-minute gaps read as 640s/tick,
and `docs/observations/README.md` names tick-rate coupling as one of three
cross-cutting artifacts every temporal finding must be checked against — a
merged cadence that includes hours of being switched off would manufacture that
artifact rather than measure it. `meta.duration_seconds` deliberately keeps its
old meaning (first event to last, downtime included) and `covered_seconds` is
added beside it, so the gap between the two *is* the downtime and neither number
has to be reconstructed. `tools.uses_per_hour` was left on `duration_seconds`
for the opposite reason: `safety.max_actions_per_hour` bounds actions per
rolling wall-clock hour, so that is the quantity it must remain comparable to.
For one file every one of these numbers is exactly what it was before, which is
Hard Constraint 5 — a test asserts `analyze_file(x)` and `analyze_files([x])`
return identical reports.

### The CLI takes globs and directories, and expands them itself

`prometheus analyze` now takes `nargs="*"`, defaulting to `logs/events*.jsonl`
— one pattern that covers both eras, matching the rotated files and a
pre-rotation `logs/events.jsonl`. Globs are expanded in Python rather than left
to the shell, because the operator who quotes the pattern (or pastes it into a
cron line, or runs it from a shell with `noglob`) is the one most likely to
have a large archive; a directory expands to its `*.jsonl` files, since
`prometheus analyze logs/` is the obvious thing to type and "no such event log"
is a bad answer to it. A pattern that matches nothing is a warning on stderr
rather than a failure, and only an empty *total* is an error: eight good logs
and one typo should still produce a report, and exiting non-zero would take the
watchdog down with it. `resolve_log_paths()` lives in `analysis.py` rather than
in `main.py`, so the watchdog and any future caller resolve "which files" the
same way they compute the statistics — the Phase-6 rule that the module owns
the work and the CLI is a wrapper.

### The onnx thread count is set by replacing `SessionOptions`, and that is stated loudly

The phase says to set the thread count "where chromadb's embedding session is
created if reachable from our code; otherwise document the workaround". The
diagnosis first, because it decides the fix: the message is
`pthread_setaffinity_np failed … Specify the number of threads explicitly so
the affinity is not set`, it is written through onnxruntime's *default* logger
(so ChromaDB's `log_severity_level = 3` on its own session does not touch it),
and it is logged at ERROR (so raising the default severity would have to hide
genuine errors to hide this). With `intra_op_num_threads` set explicitly ORT
builds no affinity plan at all — verified: the session trace flips to
`auto_set_affinity: 0` and the per-thread lines stop. So the thread count is
the fix, and the only question was reachability. ChromaDB builds its
`SessionOptions` inside a `cached_property` with no hook, which leaves two
routes. Reimplementing that property in a subclass and passing our own
embedding function was rejected twice over: it would fossilize twenty-five
lines of today's ChromaDB internals in this repo — the "two copies drift"
hazard this file keeps recording — and passing a named embedding function to
`get_or_create_collection` risks a config conflict against a `data/chroma`
that an existing deployment created with the default, which would cost the
entity its episodic memory to silence a log line. What is done instead is to
replace `onnxruntime.SessionOptions` with a subclass that presets the count in
`__init__`: ChromaDB's `so = self.ort.SessionOptions()` then returns a
pre-configured object it goes on to set its own fields on, untouched. It is a
monkeypatch of somebody else's module, so it is loud rather than clever — a
config knob (`memory.onnx_intra_op_threads`, 0 to disable), a provenance string
(`configured` / `already_configured` / `disabled` / `onnxruntime_missing` /
`unsupported`), one greppable `[onnx]` INFO line, a probe that proves the
subclass works on this build before installing it, a `restore_onnx_threads()`
that undoes it, and a failure path that degrades to noisy stderr rather than to
a broken embedder. It sets a *default*, never an override: a caller assigning
`intra_op_num_threads` afterwards still wins. And because the seam is upstream's
to move, `tests/test_operational_qol.py` drives the real
`ONNXMiniLM_L6_V2.model` through a spied `InferenceSession` and asserts the
options it receives carry both our thread count and ChromaDB's own severity —
if a ChromaDB upgrade relocates the construction, that test fails instead of
the fix quietly ceasing to work. §11 of `docs/OPERATIONS.md` documents the
container-side workaround anyway (`lxc.cgroup2.cpuset.cpus`, `taskset`), since
the phase asks for it and an operator on an unpatchable build still needs it.

### What the README table had to change, and one thing it now asserts

Phases A–E had already been recorded in the implementation-status table as they
landed, so this phase's update is the JSONL-log and analysis rows (one file per
boot; the analyzer merges a night), a new row for `memory/onnx_threads.py`, the
"Analysing a run" section rewritten around merging, one more roadmap line, and
the test counts. What is new is that `tests/test_docs.py` now pins the claims
rather than only the paths: the rotation claim is asserted against
`LoggingConfig().rotate_per_boot` so the README cannot describe a default the
config does not have, the status table is asserted to name one artifact from
every Build Plan 2 phase, and OPERATIONS.md's watchdog script is asserted not to
contain the pre-rotation filename while the *prose* around it is asserted to —
because the hazard has to be explained exactly where the fix is shown.

---

## Publish plan — landing the public artifacts

Executed as a single session against `PUBLISH_PLAN.md`. The artifacts (README,
observation paper 001, CI workflow) were operator-authored; the calls below are
about landing them, not writing them.

### The paper landed before the README, despite the plan's phase order

The plan orders README (Phase 2) before paper (Phase 3), but the new README
links to `docs/observations/2026-08-say-do-gap.md` — committing the README
first would have broken `test_links_resolve` at its own commit. "Tests green
at every commit" is the binding norm and the phase ordering is work
organization, so the paper and its index entry were committed first. The same
reasoning put the data moves (Phase 1) before both, since the paper's
`data/…` citations and appendix depend on them.

### The pending screenshot is an explicit allowlist, not a weakened link check

`docs/images/observer-directive.png` is referenced by the README but supplied
by the operator after this session. Rather than exempting missing images in
general — which would let any future broken image ship — `test_docs.py` carries
a `PENDING_OPERATOR_ASSETS` set naming exactly this file, with the instruction
to delete the entry once the file is committed. Every other link is enforced.
The alternative (skip the reference, add the image later) was forbidden by the
plan, and fabricating a stand-in image was never on the table.

### The tests badge asserts `>=`, and the tool count is an AST count

Per the plan, the badge's 1296 is asserted as a floor against a real
`pytest --collect-only` run, so added tests never rot the badge while an
inflated badge still fails; the prose counts are asserted equal to the badge so
the README cannot disagree with itself. The README's "7 tools" is checked
against the registrations in `_startup` that are not nested under an `if` —
shell is conditional on `vm.enabled`, so seven is the number every deployment
gets. An AST walk rather than a regex, because indentation is not a contract.

### The three v1-era plots were deleted, and the reference test inverted

The plan permitted deletion if nothing references them. After the README
replacement and test update, the only remaining mention is this file's own
Phase 6 entry — a decision log's history describes what was true then and is
not a live reference. Two of the three were drawn sinusoids over made-up time
axes; keeping them in a repo whose headline discipline is "measurement versus
mechanism" cost more than their archival value. The old
kept-and-referenced test became its inversion: every file that exists under
`docs/images/` must be referenced by the README, so stale images can no longer
accumulate silently.

### The data directory needed its own negation, not just the `*.jsonl` one

`.gitignore` ignores `data/` anywhere in the tree, which would have excluded
`docs/observations/data/` wholesale — and git cannot re-include a file whose
parent directory is excluded, so the plan's `!docs/observations/data/*.jsonl`
alone would have been dead. The negation pair re-includes the directory first,
then its jsonl files. No raw `run-*events*.jsonl` files existed in the repo to
move; the negation is in place so the operator's later drop is not silently
ignored, and the absence is flagged in the publish TODO rather than papered
over.
