# Prometheus: Continuity, Intentionality, and the Second Mind

You are working on Prometheus, an existing cognitive architecture for an
autonomous digital entity. This document gives you the project's purpose, an
honest map of its baseline state, hard constraints, and a phased build plan.
Read all of it before writing code.

## Session protocol — start here, every session

This plan is executed one phase per session, by fresh sessions with no memory
of prior ones. This file plus the repo IS the inter-session memory. Boot
sequence:

1. Read this entire file.
2. Read `docs/DECISIONS.md` in full. Judgment calls recorded there by earlier
   phases are BINDING on your phase — they carry the same weight as this spec,
   and where they refine or override this spec's pre-implementation sketches,
   they win.
3. Read the "State delta" block under every phase marked COMPLETE.
4. Run `git log --oneline` and skim the phase commits.
5. Precedence rule: where this plan's description of a COMPLETED phase
   disagrees with the code, THE CODE WINS — the plan's version is historical
   intent. (For your own, not-yet-built phase, this spec and DECISIONS.md
   are authoritative.)
6. Implement ONLY your assigned phase. Do not start the next one.
7. Exit protocol, before your final commit:
   - Flip your phase heading's [STATUS] tag to COMPLETE.
   - Append a "State delta" under your phase heading: 5 lines or fewer —
     what now exists, where it lives, what tests cover it.
   - Update any signature STATUS line in "Why this project exists" that your
     work changed.
   - Append your judgment calls to `docs/DECISIONS.md` (one paragraph of
     reasoning each).
   - Re-read the Hard Constraints section and confirm nothing you built
     violates it.
   - Commit with a clean, descriptive message.

Special instruction for the Phase 1 session only: before doing anything else,
replace `<BASELINE_COMMIT>` in the baseline-audit heading below with the hash
of your parent commit (`git rev-parse HEAD` before your first change), so the
audit is pinned to the code state it describes.

## Why this project exists

Prometheus began as a consciousness project, not an agent framework. The
operating thesis: the hard problem of consciousness (why subjective experience
exists) is unsolvable, but the easy problems are engineerable — and if you
solve enough of them well enough, "but is it REALLY conscious" stops being the
interesting question. The architecture targets four signatures. The STATUS
lines below are LIVING STATE — completing sessions update them, so they
reflect the repo as of the most recent completed phase:

1. **Self-referential awareness** — the internal monologue feeds forward into
   the next cognitive cycle rather than merely narrating it.
   STATUS: mostly built. Thoughts enter working memory and shape decisions, and
   the background mind closes a second, slower loop: its dreams re-enter
   working memory, and the concepts it distils out of the entity's own
   experience are surfaced back into later prompts.
2. **Temporal continuity** — persistent memory plus a self-narrative that
   connects past to present across sessions.
   STATUS: built. Drives, emotions, identity, working memory, the tick counter,
   the conversation transcript AND goals survive a restart (SelfState snapshots
   + the SQLite goal store); the previously active goal shapes the first tick
   after reboot and the entity remembers what was just said to it. Identity now
   actually mutates: background reflection adds interests and values, rewrites
   the self-narrative and drifts traits, so what persists across a restart is a
   self that living has revised — not the one it first booted with.
3. **Valenced experience** — things matter to it; outcomes have stakes that
   change future behavior.
   STATUS: mostly built. The PAD model colors prompts, and outcome valence now
   feeds back into pursuit: every tool outcome lands in the serving goal's
   valence_history, which scales its selection weight — sustained frustration
   pauses a goal, repeated frustration abandons it, success reinforces it.
4. **Intentionality** — it is curious ABOUT something, not just curious.
   STATUS: built. Drives select goals with objects (title, open questions,
   next actions, artifacts); goals shape thought, decision and retrieval each
   think-tick; even the circuit breaker forces the goal's own next action
   instead of hardcoded intent. The background mind now reflects on goal
   progress too: it feeds identity reflection and keys semantic consolidation,
   so what the entity pursues shapes what it comes to know and who it becomes.

Your job is to build the missing three without breaking the one that works.
When you face a judgment call this spec doesn't cover — and you will face
many — decide in favor of (a) the four signatures, then (b) containment (see
Hard Constraints), in that order. Record every nontrivial judgment call in
`docs/DECISIONS.md` with one paragraph of reasoning.

## Baseline audit (pre-Phase-1, commit `53567e2c55ace044bdf3fd10582476cc16910e22`) — verified, historical

This section describes the repo BEFORE Phase 1 began. It is a snapshot, not
living state: wherever it conflicts with phase [STATUS] tags, state deltas,
or the code itself, THOSE supersede this section. It exists so no session
wastes time wondering whether it is misreading the original code.

The README was copied from the pre-code spec on day two and never updated
across 54 commits. It describes the plan; the baseline code implements
Phase 1 of that plan plus operational hardening. The following dead wiring
was verified fact at the pinned commit:

- **Identity never evolves.** `Identity.add_interest`, `add_value`,
  `update_self_narrative`, `drift_trait`, `record_interaction` have zero
  callers anywhere (core, API, UI).
- **Semantic memory is disconnected.** Its only writer,
  `DreamingEngine.consolidate_to_semantic()`, is never called; nothing
  anywhere reads the knowledge graph into a prompt.
- **ProceduralMemory** is instantiated in `server.py` and never read or
  written.
- **Mood-congruent retrieval is a no-op.** `EpisodicMemory.retrieve()`
  computes `ep["relevance_boost"]`; nothing ever reads it.
- **Dreams are string concatenation.** `DreamingEngine._combine_memories`
  joins episode texts with connector phrases; no LLM involvement.
- **Chat has no history.** `ThoughtGenerator.generate_chat_response` accepts a
  `conversation_history` parameter that no caller passes.
- **Nothing persists but the diary.** Drives, emotions, identity, and working
  memory all reset on restart.
- **Retrieval queries are telemetry.** `ConsciousnessLoop._remember` queries
  episodic memory with the perception summary, which on idle ticks is drive
  telemetry ("Active drives: novelty=0.72..."). Embedding similarity against
  noise.
- **The circuit breaker hardcodes intent.** `_generate_forced_args` injects
  `"interesting projects to build"` as a search query — a hardcoded stand-in
  for the goal system that doesn't exist.

What IS strong and must be preserved: the consciousness loop structure; the
circuit breaker (evolve it, never delete it); thought dampening; failed- and
repeated-command tracking; tool-intent detection from chat text; the
`parse_path` decision provenance and greppable per-tick INFO lines; JSONL
event logging; the hardened Ollama provider (retry semantics, grammar-
constrained decoding with fallback); and the ~370-test suite. This operational
hardening is scar tissue from 8 real multi-hour runs. Every subsystem you add
must get the same observability treatment. Never regress it.

## Hard constraints — do not optimize these away

1. **CONTAINMENT.** The entity runs on its Proxmox LXC (own filesystem, SSH to
   its VM through a logged forced-command wrapper). Inference is REMOTE: a
   separate machine serves vLLM as a dumb OpenAI-compatible appliance reached
   over Tailscale. Agency stays on the LXC. You will not: move the loop to the
   inference host, add tools whose reach extends beyond the LXC and the two
   inference URLs, weaken the SSH wrapper, or add tailnet discovery of any
   kind. If a design would be "cleaner" by violating this, it is wrong.
2. **GPU topology.** Two independent single-GPU vLLM instances on 2× RTX 4090.
   Never tensor-parallel across them (no NVLink; TP=2 is measured at ~20 tok/s
   vs ~113 single-GPU). The architecture assumes two independent endpoints.
3. **Never strip or simplify existing behavior to make new features easier.**
   Wire dead subsystems up; don't delete them. The single permitted deletion
   is listed in Phase 6.
4. **No new cloud dependencies.** Everything local/self-hosted.
5. **Auditability.** Every identity mutation and every goal mutation is a
   distinct JSONL event type carrying before/after values and the episode IDs
   or reasoning that motivated it.

## Architecture decisions already made (build to these)

- **Foreground mind** = primary vLLM endpoint (GPU 0): thoughts, decisions,
  chat, reflection.
- **Background mind** = secondary vLLM endpoint (GPU 1): dreams, semantic
  consolidation, identity reflection, summarization — a default-mode network
  running on its own cadence, never blocking the foreground loop.
- **Goals are the intentionality layer:** drives select goals; goals generate
  actions; memory retrieval keys on goals.
- **SQLite** for goal and self-state persistence (already a dependency);
  ChromaDB stays for episodes.

## Build phases — in order; commit at least once per phase; tests green before advancing

### Phase 1 — Persist the self [STATUS: COMPLETE]

Implement a `SelfState` snapshot: drive values and satisfaction timestamps,
full emotional state, full identity self-model (including relationships),
working memory items, tick counter, and goal references (forward-compatible
with Phase 2). Save on graceful shutdown, every N ticks (config, default 12),
and before risky operations. Load on boot when present; provide a fresh-start
config flag. Atomic writes (temp file + rename). Include a schema version
field for future migrations. Emit snapshot/restore events to the JSONL log.

**Done when:**
- A `kill -9` mid-run followed by restart resumes with the same drive values
  (± one tick of decay), mood, working memory, and narrative — covered by
  tests.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/core/self_state.py`: `SelfStateSnapshot` (schema_version 1) +
  `SelfStateStore` (atomic temp-file/fsync/rename) + `capture_self_state` /
  `restore_self_state`; `RISKY_TOOLS` lives here too.
- `ConsciousnessLoop` gained `restore_self_state()` (called from `start()`,
  before the clock) and `snapshot_self_state(reason=...)`, fired on shutdown,
  every `persistence.snapshot_interval_ticks` ticks, and before risky tools.
- Restores entity-owned state only (drive values/timestamps, emotions,
  identity + relationships, working memory, tick counter, loop bookkeeping,
  goal refs); drive tuning, emotion baselines and `identity.name` stay
  config-owned — see `docs/DECISIONS.md`.
- New config block `persistence` (enabled / path / snapshot_interval_ticks /
  snapshot_before_risky_ops / fresh_start); JSONL events `self_state.snapshot`,
  `.restored`, `.restore_failed`, `.snapshot_failed`, `.fresh_start`.
- `tests/test_self_state.py` (44 tests incl. a real `kill -9` subprocess
  restart); suite is 439 green. Fixed in passing: `GET /api/memories?query=`
  passed `n_results` to a `limit` parameter.

### Phase 2 — Give wanting an object (the goal layer) [STATUS: COMPLETE]

`Goal` model: id, title, description, motivation (drives served, with
weights), status (active / paused / pending / completed / abandoned),
open_questions[], next_actions[], artifacts[] (paths under ~/projects),
progress_log[], valence_history[], timestamps, ticks_invested.

`GoalSystem` responsibilities:
- **Selection** each think-tick: drive pressure × goal–drive affinity ×
  staleness. The selected goal shapes the tick.
- **Spawning:** high novelty may spawn a new goal only if active goals are
  below `max_active_goals` (config, default 3); high competence deepens the
  most-invested active goal; high expression favors publishing/journaling
  about one.
- **Completion/abandonment** criteria, and a **review mode** (config flag,
  default off, but fully implemented): new goals start `pending` until
  approved/rejected via new API endpoints.

Loop integration:
- Think and decide prompts include the selected goal (description, top open
  questions, next actions). This replaces the generic "PROJECT DEPTH" prompt
  patch, which was hand-compensating for exactly this gap.
- After actions, update goal progress (artifacts touched, questions
  addressed — heuristic or LLM-extracted) into progress_log.
- **Valence coupling:** action outcomes append to the goal's valence_history;
  sustained negative valence lowers its selection weight (frustration can
  pause a goal), positive valence reinforces it. This is where signature #3
  becomes real: outcomes must change future pursuit, not just color mood
  strings.
- **Retrieval fix:** `_remember` queries become the active goal's description
  + open questions (+ new-message content when present). The telemetry-as-
  query behavior goes away. Additionally, either use `relevance_boost` to
  actually re-rank retrieved episodes or remove the computation — a no-op is
  worse than absence.
- **Goal-aware circuit breaker:** the forced action becomes the selected
  goal's top next_action; the hardcoded "interesting projects to build" query
  is removed. The breaker itself stays.

**Done when:**
- With a mock LLM, an integration test shows a goal persisting across
  restart, being selected on the next session's first think-tick, and its
  next_action proposed.
- Every decision in the JSONL log carries a goal_id.
- The forced-action rate is computable from logs
  (`parse_path=circuit_breaker_forced`) — this is the project's headline KPI
  and should trend toward zero in real runs.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/core/goals.py`: `Goal` + `GoalStore` (SQLite, `data/goals.db`) +
  `GoalSystem` (selection = pressure×affinity×staleness×valence; novelty spawning
  w/ LLM + heuristic fallback; frustration pause/abandon; completion; review mode);
  new `goals` config block; JSONL events `goal.spawned/.selected/.progress/.status_changed`.
- Loop: goal selection precedes retrieval; `_remember` keys on goal+messages
  (telemetry query gone); prompts carry the goal (PROJECT DEPTH replaced); breaker
  forces the goal's top next_action (hardcoded query removed); outcomes couple into
  `valence_history`; every decision and tick event carries `goal_id`.
- API: `GET /api/goals[?status=]`, `GET /api/goals/{id}`, `POST .../approve|reject`.
  Snapshot's `GoalRefsSnapshot` now carries active_goal_id/goal_ids/last_spawn_tick.
- `EpisodicMemory.retrieve` now re-ranks by `relevance_boost` (mood congruence real).
- `tests/test_goals.py` (68 tests incl. restart-persistence integration test) plus
  API/prompt/memory additions; suite is 522 green.

### Phase 3 — vLLM provider (remote, two endpoints) [STATUS: COMPLETE]

> **Containment reminder, restated here because this is the phase where it is
> most at risk:** the two configured endpoints are the entity's ONLY remote
> reach. No endpoint discovery, no port probing, no health checks against
> anything but the configured base URLs, no additional URLs of any kind. A
> "helpful" network capability added here is a constraint violation, not a
> feature.

Add a `vllm` provider: OpenAI-compatible `/v1/chat/completions` against
configured base URLs. Structured decisions via vLLM guided_json (extra_body),
falling back to `response_format: json_object` plus schema-in-prompt —
mirroring the Ollama provider's two-tier defense against parse failures
silently making the entity passive. Copy the Ollama retry semantics exactly:
retry connect errors and 5xx, never read timeouts. Prewarm/health-check on
startup (against the configured base URLs only). Config gains `llm.primary`
and `llm.background` blocks (each with provider, base_url, model, params);
background falls back to primary when unset. Support an API key header (the
server will require one).

**Done when:**
- Existing tests stay green.
- The new provider is unit-tested against a mock server, including the
  structured-output fallback path.
- The loop boots end-to-end with primary=vllm against a mocked endpoint.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/llm/vllm.py`: `VLLMProvider` (OpenAI-compatible, bearer API key, Ollama's
  exact retry policy, `guided_json` → `json_object`+schema-in-prompt fallback that latches
  off only on 4xx, `health_check()`/`prewarm()` on the configured URL only, provenance via
  `last_structured_path` + `[vllm:<role>]` INFO lines); registered as provider `vllm`.
- `LLMConfig` gained `primary`/`background` overlay blocks (shared defaults + per-endpoint
  overrides, background→primary fallback), `extra_params`, `role`, `resolve_primary()` /
  `resolve_background()`; nested endpoint blocks rejected at load; example config now
  documents the two-GPU deployment.
- `PrometheusApp` resolves both endpoints, opens/health-checks/prewarms only the primary
  (events `llm.health`, `llm.prewarm`) and now closes it on shutdown; `ConsciousnessLoop`
  and the CLI banner read the resolved primary. Phase 4 owns the background provider.
- `tests/test_vllm.py` (55 tests: mock-server units, both structured tiers, containment
  assertions, loop tick + start/stop, full `_startup` on vllm) plus config-resolution and
  factory tests; suite is 590 green.
- Noted, not fixed: `consciousness.base_tick_rate` has no reader — documented as such in
  config rather than silently rewiring the cadence (see DECISIONS.md).

### Phase 4 — The background mind [STATUS: COMPLETE]

> **Containment reminder:** the background mind gets NO tools and NO network
> access beyond its own LLM endpoint. It reads and writes memory stores and
> identity; it never touches shell, web, files outside data/, or anything
> else. It is a mind, not an agent.

Note for this session in particular: this phase consumes Phase 2's Goal model
and Phase 3's provider config. The sketches of those in this file are
pre-implementation intent; the code and the DECISIONS.md entries from those
phases are the real interface. Read them first.

A `BackgroundCognition` worker: its own asyncio task, its own LLM handle
(background endpoint), its own cadence config, fully failure-isolated — a
background crash must never affect the foreground loop.
- **Dreams, for real:** replace the string-concatenation `_combine_memories`
  path with a background-LLM call composing selected episodes into a dream
  with themes and insights. Store each dream as an episode
  (source="dream", low-moderate importance) so dreams become retrievable
  memories.
- **Semantic consolidation, connected both ways:** periodically extract
  concepts/relations from recent episodes into the knowledge graph
  (LLM-driven, replacing or augmenting the word-frequency stub), AND add a
  knowledge section to `PromptBuilder` that surfaces graph facts relevant to
  the active goal. A write path without a read path is how this subsystem
  died the first time.
- **Identity reflection:** every M background cycles, analyze recent episodes
  and goal progress, then call the baseline-dead mutation methods:
  `add_interest`, `add_value`, `update_self_narrative`, `drift_trait`
  (cap drift at ≤0.02 per trait per pass), and `record_interaction` for the
  user relationship. Every mutation event must cite the episode IDs that
  motivated it.
- **Session summaries:** compress old episodes into summary episodes to keep
  retrieval sharp over long horizons.

All background outputs are distinct JSONL event types (dream, consolidation,
identity_mutation, summary) with inputs and outputs recorded.

**Done when:**
- With mocked LLMs, a simulated run produces: a stored dream episode;
  concepts in semantic.db that subsequently appear in a foreground prompt;
  an identity mutation with a complete audit trail.
- Tests cover cadence, non-blocking behavior, and failure isolation.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/core/background.py`: `BackgroundCognition` — own asyncio task, own LLM
  handle, per-phase failure isolation; dreams / semantic consolidation / identity
  reflection (drift hard-capped at `max_trait_drift`) / session summaries, each on its
  own cycle cadence, plus `request_dream` for off-cadence requests.
- Dreams are LLM-composed (`DreamingEngine` gained an `llm`; the concatenation path
  stays as fallback) and stored as `source="dream"` episodes; the rest drive now
  *requests* a dream instead of awaiting one on the tick.
- Read path restored: `SemanticMemory.recall_for_query` + `PromptBuilder`'s "What You
  Know About This" section put consolidated concepts back into foreground prompts.
- New config block `background`; the background mind runs on Phase 3's
  `llm.background` endpoint via `LLMConfig.resolve_background()`. Events
  `background.cycle/.dream/.consolidation/.summary/.identity_reflection/.phase_failed`
  plus one `identity.*` event per mutation; `GET /api/background`.
- `tests/test_background.py` (68 tests); suite is 590 green. Fixed in passing:
  `retrieve_recent` dropped valence and truncated before sorting; `SemanticMemory`
  opened its SQLite connection thread-bound.

### Phase 5 — Safety rails (the in-repo half of containment) [STATUS: COMPLETE]

- **Action rate limiter:** configurable max meaningful tool actions per
  rolling hour (default 60), using the existing meaningful_tools set. On
  breach: forced REST plus a loud log event.
- **Kill file:** if `data/STOP` exists at tick start, snapshot state and halt
  cleanly. Document `touch data/STOP` as the manual brake; the host watchdog
  will use it too.
- **Outbound audit:** `web_fetch` and `api_caller` emit a `net_request` event
  with the full URL before every request.
- Verify the goal review mode end-to-end via its API endpoints.
- **Write `docs/OPERATIONS.md`** documenting the host-level measures the
  operator must configure outside this repo: Tailscale ACLs restricting the
  LXC's node to only the two vLLM ports on the inference host; vLLM bound to
  the tailscale interface with API-key auth; nightly Proxmox snapshots of the
  container; a host-side cron watchdog that checks event-log heartbeat and
  anomaly rate and creates the STOP file; off-box shipping of `logs/*.jsonl`.
  Also document the new risk class plainly: persistent goals make prompt
  injection persistent (a fetched page can now seed a goal the entity returns
  to), and the mitigations are the audit events, review mode, and egress
  logging.

**Done when:**
- Rate limiter and kill file have test coverage.
- OPERATIONS.md exists and matches the code.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/core/safety.py`: `MEANINGFUL_TOOLS` (hoisted from the loop, now shared
  with the circuit breaker) + `ActionRateLimiter` (rolling window, persisted in
  `LoopSnapshot.action_rate_window`) + `KillFile` (fail-closed, carries the watchdog's
  note); new `safety` config block.
- Loop: every decision path passes one rate-limit choke point — a breach substitutes a
  forced REST with `parse_path="rate_limited_rest"` (the breaker included); `data/STOP`
  is checked at tick start AND at boot, snapshotting (`reason="kill_file"`) and halting
  the loop + background mind while the API stays up. Events `safety.rate_limited` /
  `.kill_file`; `GET /api/safety`; state carries `halted_by_kill_file`.
- `prometheus/tools/audit.py`: `audit_net_request` emits `net_request` with the full URL
  BEFORE each request in `web_fetch`, `api_call` and all three `web_search` providers
  (headers/bodies never logged); `_startup` wires the sink, asserted by test.
- `docs/OPERATIONS.md`: Tailscale ACLs, vLLM binding + API-key auth, SSH forced command,
  `vzdump`, watchdog, off-box log shipping, the in-repo rails, and the persistent
  prompt-injection risk class with its mitigations.
- `tests/test_safety.py` (65 tests, incl. review mode end-to-end through its API and
  AST containment checks); suite is 725 green.

### Phase 6 — Say true things (docs, hygiene, analysis, UI) [STATUS: COMPLETE]

- Rewrite the README around the four signatures, each with an honest
  implementation status, and ground the "Why" section in the project's actual
  origin (consciousness architecture; hard problem vs. engineerable easy
  problems). Add an implementation-status table covering every advertised
  subsystem. Check the roadmap boxes that are actually done and restate the
  roadmap to match post-Phase-5 reality.
- Delete `PROJECT_SPEC.md` (byte-identical duplicate of the README). This is
  the only permitted deletion.
- **Observations framework** — create `docs/observations/` with a README that
  does two things:
  1. Explains that five run-observation writeups (runs 2, 3, 4, 5, 7 —
     measured drive dynamics from the v1 architecture) will live there,
     supplied by the operator. Do NOT invent numbers, results, or
     observations under any circumstances.
  2. Defines the epistemic taxonomy every paper must be audited against
     before inclusion, and the required header format. Every paper gets a
     header carrying: the commit hash of the code its run executed on, and an
     epistemic status per finding, one of —
     - **mechanism-verified** — the number reflects a hardcoded pathway
       (satisfy tables, heuristics, forced args, thresholds) operating as
       designed; publishable as engineering validation of the drive
       dynamics, not as emergent behavior;
     - **behavioral** — the causal pathway routes through the LLM's choice
       under architectural pressure; requires `parse_path` evidence from the
       tick logs (`structured` decisions, not `circuit_breaker_forced` /
       `heuristic` / `cooldown_redirect`);
     - **artifact-corrected** — the original interpretation attributed
       causation through a wire that did not exist at that commit; the
       corrected reading is stated alongside the original.
     The README also flags the three cross-cutting artifact checks: version
     confound (cross-run comparisons are valid only if the measured mechanism
     didn't change between the two pinned commits), tick-rate coupling
     (temporal findings must be restated in wall-clock seconds, not ticks),
     and bucket boundaries (mood findings must report continuous
     valence/arousal, not threshold-cut labels). Frame the papers as
     v1-architecture baseline documents.
- **Analysis CLI:** implement `prometheus analyze <events.jsonl>` producing,
  per run: decision counts by `parse_path`; forced-action rate (the headline
  KPI); goal-tagged vs untagged decision counts; drive trajectories in
  wall-clock time; mood statistics from continuous valence/arousal values;
  tool-use frequency and failure rates; background-mind event counts (dreams,
  consolidations, identity mutations). Build it as an importable module with
  a thin CLI wrapper, so the host-side watchdog documented in OPERATIONS.md
  can reuse the same computations for its anomaly checks. This tool is what
  makes the paper audit repeatable and gives every future run its statistics
  for free.
- Wire chat history: maintain a rolling conversation transcript and pass it
  through to `generate_chat_response`.
- Reference or relocate the three root-level PNGs; add a "watch it run"
  section (how to launch a live demo, where the Observer UI lives).
- Replace consciousness overclaims: the system prompt's "genuine inner
  experience" becomes honest language (e.g., "an autonomous digital entity
  with drives, memories, and continuity"); the README's "not because we faked
  it" framing goes. The four-signatures framing is stronger than the claims
  were.
- **Observer UI:** add a Goals panel (active and pending goals, progress,
  valence sparkline, approve/reject controls when review mode is on) and a
  Background Mind feed (dreams, consolidations, identity mutations streaming
  live). Match the existing UI's design system and polish — this repo is a
  portfolio artifact; the new panels must look deliberate, not bolted on.

**Done when:**
- A technical reader who greps the code finds the README accurate.
- `docs/observations/README.md` exists with the taxonomy and header format;
  no fabricated content anywhere under it.
- `prometheus analyze` runs against a real or synthetic events.jsonl and
  emits all listed statistics; covered by tests against a synthetic log.
- The UI builds and renders both new panels against the live state API and
  WebSocket stream.
- Hard Constraints re-read; no violations.

**State delta:**
- `prometheus/analysis.py` + `prometheus analyze <log>` (`--json` / `--since`): parse_path counts,
  forced-action rate, goal-tagged decisions, wall-clock drive trajectories, continuous mood stats,
  tool failure rates, background/identity/continuity/safety counts. Tick events now log
  `tool_name`/`tool_success` (old logs fall back to the `Error:` prefix); OPERATIONS.md's watchdog calls it.
- Chat history wired: a rolling transcript (`consciousness.chat_history_turns`, persisted in
  `LoopSnapshot`) reaches `generate_chat_response`; the entity answers the newest message with the
  rest behind it. The system prompt's "genuine inner experience" is now honest language.
- README rewritten around the four signatures with an implementation-status table naming the dead
  wiring; `PROJECT_SPEC.md` deleted; PNGs → `docs/images/` (two are illustrations, said so);
  `docs/observations/README.md` is the taxonomy + header spec, with no invented content.
- Observer UI: Goals panel (valence sparklines, approve/reject under review mode) and a live
  Background Mind feed; the WebSocket forwards `goal.*` / `background.*` / `identity.*` / `safety.*`;
  `Goal.panel_dict()` backs `GET /api/goals`. Verified in a browser against a live server.
- `tests/test_analysis.py`, `test_chat_history.py`, `test_docs.py` plus API/background/prompt
  additions; suite is 829 green. Raised, not fixed: `ProceduralMemory` and
  `ConsolidationEngine.apply_forgetting()` still have no callers (see `docs/DECISIONS.md`).

## Engineering norms

- Every new subsystem gets the observability treatment the decision engine
  already has: a provenance field analogous to `parse_path`, a greppable
  per-cycle INFO line, structured JSONL events.
- Tests for all new logic; mock LLM providers for loop/goal/background tests;
  the suite is green at every phase commit; never weaken an existing test to
  pass.
- Type hints and pydantic models consistent with the codebase; all new knobs
  in config.yaml with documented defaults in config.example.yaml.
- Clean, descriptive commit messages; at least one coherent commit per phase.
- If you find additional dead wiring or bugs beyond the baseline audit, fix
  small ones in place and note them in `docs/DECISIONS.md`; raise larger ones
  there instead of silently expanding scope.

## Explicitly out of scope — do not build

- The System-1 intuition model / cognitive router from
  `docs/FUTURE_ARCHITECTURE.md` (premature until goal-era behavioral data
  exists).
- Multi-agent anything.
- Emotion-system redesign beyond the `relevance_boost` fix and the
  goal-valence coupling specified in Phase 2.
- Any tool that expands the entity's reach: no new network tools, no
  credentials on the LXC, no tailnet discovery.
- Model fine-tuning or embedding-service changes beyond what Phase 3 needs.

## Definition of done for the whole engagement

From a fresh clone: tests green; `prometheus start` against two mocked
OpenAI-compatible endpoints boots, restores prior self-state, selects a
persisted goal, and the JSONL log shows goal-tagged decisions, background-
mind events, and audit-tagged identity mutations; the README matches the
code; OPERATIONS.md tells the operator exactly what to configure outside the
repo; `prometheus analyze` turns any run's log into its statistics. The
one-line test of success: the forced-action rate — the fraction of decisions
with `parse_path=circuit_breaker_forced` — is now a measurable number that
real runs can drive toward zero.