# Prometheus: Continuity, Intentionality, and the Second Mind

You are working on Prometheus, an existing cognitive architecture for an
autonomous digital entity. This document gives you the project's purpose, an
honest map of its current state, hard constraints, and a phased build plan.
Read all of it before writing code.

## Why this project exists

Prometheus began as a consciousness project, not an agent framework. The
operating thesis: the hard problem of consciousness (why subjective experience
exists) is unsolvable, but the easy problems are engineerable — and if you
solve enough of them well enough, "but is it REALLY conscious" stops being the
interesting question. The architecture targets four signatures:

1. **Self-referential awareness** — the internal monologue feeds forward into
   the next cognitive cycle rather than merely narrating it.
   STATUS: partially built. Thoughts enter working memory and shape decisions.
2. **Temporal continuity** — persistent memory plus a self-narrative that
   connects past to present across sessions.
   STATUS: missing. Nothing but the episode DB survives a restart; identity
   never mutates.
3. **Valenced experience** — things matter to it; outcomes have stakes that
   change future behavior.
   STATUS: half-built. A PAD emotional model runs and colors prompts, but
   valence never feeds back into what the entity chooses to pursue.
4. **Intentionality** — it is curious ABOUT something, not just curious.
   STATUS: missing. Drives are objectless scalars; a static drive→tool table
   is a scheduler, not motivation.

Your job is to build the missing three without breaking the one that works.
When you face a judgment call this spec doesn't cover — and you will face
many — decide in favor of (a) the four signatures, then (b) containment (see
Hard Constraints), in that order. Record every nontrivial judgment call in
`docs/DECISIONS.md` with one paragraph of reasoning.

## Honest current state (verified against the code — do not re-litigate)

The README was copied from the pre-code spec on day two and never updated
across 54 commits. It describes the plan; the code implements Phase 1 plus
operational hardening. The following dead wiring is verified fact:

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

### Phase 1 — Persist the self
Implement a `SelfState` snapshot: drive values and satisfaction timestamps,
full emotional state, full identity self-model (including relationships),
working memory items, tick counter, and goal references (forward-compatible
with Phase 2). Save on graceful shutdown, every N ticks (config, default 12),
and before risky operations. Load on boot when present; provide a fresh-start
config flag. Atomic writes (temp file + rename). Include a schema version
field for future migrations. Emit snapshot/restore events to the JSONL log.
**Done when:** a `kill -9` mid-run followed by restart resumes with the same
drive values (± one tick of decay), mood, working memory, and narrative —
covered by tests.

### Phase 2 — Give wanting an object (the goal layer)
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
**Done when:** with a mock LLM, an integration test shows a goal persisting
across restart, being selected on the next session's first think-tick, and
its next_action proposed; every decision in the JSONL log carries a goal_id;
the forced-action rate is computable from logs (`parse_path=
circuit_breaker_forced`) — this is the project's headline KPI and should
trend toward zero in real runs.

### Phase 3 — vLLM provider (remote, two endpoints)
Add a `vllm` provider: OpenAI-compatible `/v1/chat/completions` against
configured base URLs. Structured decisions via vLLM guided_json (extra_body),
falling back to `response_format: json_object` plus schema-in-prompt —
mirroring the Ollama provider's two-tier defense against parse failures
silently making the entity passive. Copy the Ollama retry semantics exactly:
retry connect errors and 5xx, never read timeouts. Prewarm/health-check on
startup. Config gains `llm.primary` and `llm.background` blocks (each with
provider, base_url, model, params); background falls back to primary when
unset. Support an API key header (the server will require one).
**Done when:** existing tests stay green; the new provider is unit-tested
against a mock server including the structured-output fallback path; the loop
boots end-to-end with primary=vllm against a mocked endpoint.

### Phase 4 — The background mind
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
  and goal progress, then call the currently-dead mutation methods:
  `add_interest`, `add_value`, `update_self_narrative`, `drift_trait`
  (cap drift at ≤0.02 per trait per pass), and `record_interaction` for the
  user relationship. Every mutation event must cite the episode IDs that
  motivated it.
- **Session summaries:** compress old episodes into summary episodes to keep
  retrieval sharp over long horizons.
All background outputs are distinct JSONL event types (dream, consolidation,
identity_mutation, summary) with inputs and outputs recorded.
**Done when:** with mocked LLMs, a simulated run produces a stored dream
episode; concepts in semantic.db that subsequently appear in a foreground
prompt; an identity mutation with a complete audit trail; and tests cover
cadence, non-blocking behavior, and failure isolation.

### Phase 5 — Safety rails (the in-repo half of containment)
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
**Done when:** rate limiter and kill file have test coverage; OPERATIONS.md
exists and matches the code.

### Phase 6 — Say true things (docs, hygiene, UI)
- Rewrite the README around the four signatures, each with an honest
  implementation status, and ground the "Why" section in the project's actual
  origin (consciousness architecture; hard problem vs. engineerable easy
  problems). Add an implementation-status table covering every advertised
  subsystem. Check the roadmap boxes that are actually done and restate the
  roadmap to match post-Phase-5 reality.
- Delete `PROJECT_SPEC.md` (byte-identical duplicate of the README). This is
  the only permitted deletion.
- Create `docs/observations/` with a README explaining that five
  run-observation writeups (runs 2, 3, 4, 5, 7 — measured drive dynamics)
  will live there; the operator supplies them. Do NOT invent numbers,
  results, or observations under any circumstances.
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
**Done when:** a technical reader who greps the code finds the README
accurate, and the UI builds and renders both new panels against the live
state API and WebSocket stream.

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
- If you find additional dead wiring or bugs beyond the list above, fix small
  ones in place and note them in `docs/DECISIONS.md`; raise larger ones there
  instead of silently expanding scope.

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
repo. The one-line test of success: the forced-action rate — the fraction of
decisions with `parse_path=circuit_breaker_forced` — is now a measurable
number that real runs can drive toward zero.