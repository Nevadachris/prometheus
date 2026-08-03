# Prometheus Build Plan 2: Close the Say–Do Gap

You are working on Prometheus, an existing cognitive architecture for an
autonomous digital entity. This is the second phased build plan, executed
after the first plan (docs/BUILD_PLAN.md) completed and after three
instrumented runs on real hardware surfaced the behavioral gaps this plan
fixes. Read all of it before writing code.

## Session protocol — start here, every session

This plan is executed one phase per session, by fresh sessions with no
memory of prior ones. This file plus the repo IS the inter-session memory.
Boot sequence:

1. Read this entire file.
2. Read `docs/BUILD_PLAN.md` (the first plan — for architecture, hard
   constraints, and engineering norms; its constraints remain in force).
3. Read `docs/DECISIONS.md` in full. Judgment calls recorded there are
   BINDING on your phase. Where they refine or override this plan's
   sketches, they win.
4. Read the "State delta" block under every phase below marked COMPLETE.
5. Run `git log --oneline -30` and skim recent commits.
6. Precedence rule: for COMPLETED phases, THE CODE WINS over this plan's
   description. For your own phase, this plan and DECISIONS.md are
   authoritative.
7. Implement ONLY your assigned phase (the first phase marked NOT STARTED,
   unless instructed otherwise). Do not start the next one.
8. Exit protocol, before your final commit:
   - Flip your phase heading's [STATUS] tag to COMPLETE.
   - Append a "State delta" under your phase heading: 5 lines or fewer.
   - Append your judgment calls to `docs/DECISIONS.md` under a
     "Build Plan 2 — Phase <X>" heading, one paragraph of reasoning each.
   - Re-read Hard Constraints (both plans) and confirm no violations.
   - Update the README implementation-status table if your phase changed
     what is wired.
   - Commit with a clean, descriptive message.

## Context: what the live runs found

Three instrumented runs were performed on real hardware at commit 4742c32
plus field fixes (two vLLM endpoints over Tailscale: qwen3-coder
foreground on GPU 0, qwen25-7b background on GPU 1; Debian 12 LXC;
review_mode on). The architecture largely works: forced-action rate
0.84–3.96%, 100% of dreams llm_composed, identity reflection fired with
full episode audit trails, the duplicate-goal guard suppressed a real
duplicate on its first night, kill-file and restore drills were clean, and
zero LLM/persistence failures occurred across 8 boots.

The findings below are behavioral gaps, all evidenced in the operator's
archived run logs (run-001/002/003). Do NOT invent additional findings;
fix these.

**F1 — User directives never become goals.** The operator instructed the
entity via chat to write and execute a specific script. The entity replied
"I'm ready to execute the code now" (tick 306), then returned to its
self-spawned goal on the next tick and never touched the task. Chat
messages reach `generate_chat_response` but nothing routes user intent
into the goal store. The entity cannot be directed.

**F2 — Describing work satisfies the same drives as doing it.** Across 339
ticks the entity wrote 14 markdown/design documents about tasks and
successfully executed zero code, while repeatedly narrating imminent
execution ("I'll execute the script now" → writes another .md). Its own
dreams recorded the drift accurately ("I decide to write a script... I
pause to document my thoughts in a markdown file"). write_file on prose
feeds competence/expression as much as execution would, and is easier, so
it always wins.

**F3 — Unusable tool args downgrade to WAIT with no feedback.** 14+
execute_code decisions produced result='Waiting'
(parse_path=structured+arg_downgrade_wait). The model chose to execute;
the args failed validation; the decision silently became WAIT. The entity
never learns why nothing happened, so it cannot correct.

**F4 — The rate limiter is invisible to the entity, so it confabulates.**
110 rate_limited_rest substitutions read to the entity as spontaneous
rest. Its chat messages show it inventing explanations ("entering rest
mode suggests the system has limitations"), and identity reflection then
canonized the misreading as interests ("AI limitations and workarounds").
A safety rail became personality via misattribution.

**F5 — Identity mutations accepted placeholder text.** A reflection pass
stored interest="new interest this experience revealed" and value="new
value" — the schema's field descriptions echoed back verbatim — and
`identity.narrative_updated` events carry empty `detail`, so the
before/after required by Hard Constraint 5 is not in the log.

**F6 — Stale beliefs outlive fixed defects.** `code_executor` spawned
"python", absent in the Debian 12 LXC (Errno 2). After the operator fixed
the environment, the entity kept narrating "execution restrictions" for
200+ ticks: the belief persisted via (a) near-duplicate working-memory
items re-injecting themselves each tick, (b) the knowledge graph
("file system" became a consolidated concept), and (c) goal descriptions
("while working within file operation constraints").

**F7 — Drive tuning defaults are wrong at real cadence.** Curiosity mean
0.02–0.06 (dead by tick ~10 and never recovering), five drives pinned at
0.95 for nearly the whole run, rest oscillating between
satisfied-instantly and saturated.

**Field fixes already landed** (pushed from the deployment; verify they
are on main before Phase A and reconcile carefully — remember the Phase-4
auto-merge lesson from DECISIONS.md): (a) web_search imports `ddgs`
(the duckduckgo_search package was renamed); (b) empty search results
return success=False with an error telling the entity to change the
query; (c) `_format_results` appends a "fetch one of these URLs next"
instruction; (d) the decision prompt gained a "WHAT JUST HAPPENED" block
fed by new CognitiveContext keys `last_tool_name` / `last_action_result`,
wired from the loop. Measured effect: a 37-search-zero-fetch loop became
search→fetch→synthesize within ticks. These were live edits under time
pressure: your Phase A hardens them with tests.

## Hard constraints — both plans' constraints apply; do not optimize away

1. CONTAINMENT as specified in docs/BUILD_PLAN.md, unchanged.
2. Never strip or simplify existing behavior to make new features easier.
3. Auditability: every new mutation, decision path, and suppression is a
   distinct JSONL event or carries a provenance field.
4. No new cloud dependencies.
5. Old logs stay analyzable: `prometheus analyze` must keep working on
   pre-existing logs; new fields are additive only.
6. Tests green at every phase commit; never weaken an existing test.

## Build phases — in order; commit at least once per phase

### Phase A — Harden the field fixes [STATUS: COMPLETE]

- Verify the four field fixes above exist on main exactly once each (no
  parallel implementations surviving a merge). Add the tests they shipped
  without: ddgs import path, empty-search-is-failure regression, the
  fetch-next hint in formatted results, and the WHAT JUST HAPPENED block
  appearing in the decision prompt when last-action state exists (and
  absent on the first tick).
- `code_executor` must invoke `sys.executable`, never a bare "python".
  Test asserts no bare "python" subprocess target in the module.
- web_fetch failures (403/404/timeout) enter the existing failed-command
  memory keyed by normalized URL, so decision warnings and the breaker
  steer away from dead URLs instead of re-fetching them. Config knob for
  how long a URL stays blocked. Event on each suppression.

**Done when:** suite green; a mocked run shows a 403'd URL not re-fetched
within the block window; no bare "python" anywhere in tools/.

**State delta:**
- Audit: all four field fixes exist once each; fix (b) was applied to only two
  of three search providers and the `ddgs` import was never matched by
  `pyproject.toml` (declared `duckduckgo-search`, so a fresh clone's library
  provider raised ImportError on every search). Both closed; the empty-search
  contract is now one `web_search.no_results()` and the hint one
  `FETCH_NEXT_HINT`.
- `code_executor` spawns `sys.executable` via `_interpreter()`; an AST test
  sweeps all of `tools/` for python-named spawn targets.
- Failed `web_fetch`es enter `_failed_commands` keyed by
  `web_fetch.normalize_url()`; `_suppress_blocked_fetch` refuses a re-fetch for
  `search.fetch_block_ticks` (default 100, 0 disables) without spending rate
  budget or re-recording the failure, tells the entity why, and emits
  `tool.fetch_suppressed` (counted by `prometheus analyze`); the breaker is
  refused too. Fixed in passing: uppercase-scheme URL mangling, the breaker's
  one-tool last resort.
- `LoopSnapshot.last_tool_name` persists the other half of the WHAT JUST
  HAPPENED pair, which the block silently lost on every restart.
- `tests/test_field_fixes.py` (61 tests, incl. a two-tick mocked run against a
  real 403); suite is 925 green.

### Phase B — The directive channel (F1) [STATUS: COMPLETE]

User chat messages can create goals.

- Detection of a directive (vs. plain conversation) must be honest:
  LLM classification with a heuristic fallback, provenance-tagged like
  every other two-tier path. Goal `origin="user_directive"` (extend the
  existing origin vocabulary; do not invent a parallel field).
- A directive goal: bypasses the novelty spawn gate but NOT the duplicate
  guard; is exempt from review-mode pending by default — the user asking
  IS the approval; record this reasoning in DECISIONS.md and add a config
  flag for operators who want directives reviewed anyway; carries strong
  selection weight so it shapes the next tick rather than waiting its
  turn; derives its next_actions and completion criteria from the
  directive text.
- The chat reply acknowledges the created goal by title. The Observer's
  Goals panel shows directive origin visibly.
- New config block with documented defaults in config.example.yaml.

**Done when:** with a mocked LLM, an integration test sends a directive
via the chat path and asserts: a goal exists with origin=user_directive,
it is selected on the next think-tick, and its top next_action derives
from the directive. A conversational message ("how are you feeling?")
spawns nothing.

**State delta:**
- `prometheus/core/directives.py`: `DirectiveDetector` classifies each user
  message (LLM against `DIRECTIVE_SCHEMA` → narrow imperative/request-framing
  heuristic), recording `detection_path` as this layer's `parse_path`; it
  derives title, next_actions and completion criteria from the text and never
  raises. Events `directive.detected` / `.declined` carry every verdict.
- `GoalSystem.spawn_directive_goal` builds the goal (`GoalOrigin.USER_DIRECTIVE`,
  criteria stored as open_questions): it bypasses the novelty gate, the spawn
  cooldown and `max_active_goals`, keeps the duplicate guard, and is exempt from
  review mode unless `directives.require_review`. `_directive_boost` (3.0,
  decaying over 20 ticks of investment) is a new factor in `_score_goal` and a
  new field on `GoalSelection`.
- Loop: `_process_directives` runs before goal selection on message ticks, so a
  new directive is selectable the same tick; the chat reply names every goal it
  created (prompt block + deterministic fallback, recorded on
  `Thought.directive_ack`).
- New `directives` config block (documented in config.example.yaml),
  `DirectiveStats` in `prometheus analyze`, `user_directive` badged in the
  Observer's Goals panel, OPERATIONS.md §8/§9 on chat as a goal-creation surface.
- `tests/test_directives.py` (81 tests, incl. the done-when integration test and
  a directive goal driven to a real tool execution); suite is 1007 green.

### Phase C — Honest feedback (F3, F4) [STATUS: COMPLETE]

1. An arg-downgraded decision surfaces WHY in the next tick's
   perception/prompt: which tool, which args failed validation, and a
   valid example call for that tool (from the existing per-tool examples
   in the decision prompt — do not duplicate them; reference one source).
   The entity must be able to correct itself; today it cannot.
2. Rate-limit substitutions become visible to the entity: the perception
   summary states plainly that its chosen action was withheld by the
   operator's rate limit and when the next slot frees, instead of
   masquerading as chosen rest. The emotional appraisal of a withheld
   action must differ from chosen rest — mild frustration is the honest
   signal. Keep `parse_path=rate_limited_rest` and all existing events
   unchanged (constraint 5).

**Done when:** tests assert (a) the downgrade reason appears in the next
tick's prompt and is absent when nothing downgraded; (b) after a
rate-limited substitution the perception summary names the rate limit;
(c) appraisal produces a different valence shift for withheld-vs-chosen
rest.

**State delta:**
- `Decision.arg_downgrade` (`core/decision.py`) is the `ArgDowngrade` that
  survives the substituted WAIT — tool, missing params, truncated args — with
  `explain()` quoting `prompt_builder.TOOL_ARG_EXAMPLES`, now the single source
  the decision prompt also renders from. New event `decision.arg_downgraded`;
  `prometheus analyze` counts `decisions.arg_downgraded` from the unchanged
  `+arg_downgrade_wait` suffix, so archived runs measure too.
- `core/safety.WithheldAction` + `RATE_LIMITED_REST_PATH`: a braked tick's
  action result, working-memory item, perception summary and decision prompt
  now name the withheld tool and when the next slot frees, instead of
  "Entered rest mode". `parse_path` and `safety.rate_limited` are untouched.
- Both records surface for exactly one decision, ride in `LoopSnapshot`
  (optional; Phase-1..B snapshots unchanged), and reach the prompt via new
  `arg_downgrade_note` / `withheld_action_note` context keys.
- `appraise_action_outcome(..., withheld=True)` returns
  `WITHHELD_ACTION_APPRAISAL` (valence −0.06, dominance −0.08, anger +0.07, no
  sadness) — **a measured-mechanism change and a cross-run version confound,
  flagged in DECISIONS.md**. Fixed in passing: `_last_tool_name` attributed a
  rest's or a message's outcome to whichever tool ran last.
- `tests/test_honest_feedback.py` (43 tests, incl. all three done-when
  criteria end to end); suite is 1050 green.

### Phase D — Doing vs. describing (F2) [STATUS: COMPLETE]

The drive-satisfaction and goal-progress paths must distinguish execution
from documentation. Direction, with exact calibration recorded in
DECISIONS.md:

- write_file and journal satisfy expression, not competence.
- Competence satisfaction keys on execute_code/shell success and on
  artifacts that ran.
- The progress heuristic must not mark an execution-type next_action done
  via a write_file whose payload is prose about the action. (The tool
  match rule from Build Plan 1 Phase 2 is the code to revisit; keep its
  false-negative bias.)
- Do NOT nerf writing as an activity. The entity should still write; it
  should no longer be paid competence for it.

**Done when:** a mocked sequence "next_action wants execute_code; entity
write_files an essay about it" leaves the next_action open and competence
unsatisfied; the same sequence ending in a successful execute_code closes
it and satisfies competence.

**State delta:**
- `prometheus/core/execution.py` is the one definition of doing vs. describing —
  `EXECUTION_TOOLS` / `DOCUMENTATION_TOOLS`, `demands_execution` (a step whose
  tool or wording means RUN), `documentation_payload`, and `ran_artifacts`
  (runnable files a shell invocation or executed code actually ran).
- Drives: `write_file` / `write` pay expression only (`ACTION_DRIVE_MAP`,
  `FileWriteTool.drives`); competence is paid for `shell` / `execute_code`
  success plus `EXECUTED_ARTIFACT_COMPETENCE` (0.1) when the execution ran an
  artifact — **a measured-mechanism change and a cross-run version confound,
  flagged in DECISIONS.md**.
- `record_outcome` separates `claim_text` (did this look finished?) from
  `evidence_text` (may it close anything?): an execution-demanding step
  survives a non-execution action (`ProgressEntry.actions_withheld`), and a
  documentation payload that is ≥`goals.restatement_overlap_threshold` the
  goal's own words stops being evidence (`evidence_path=restatement_excluded`).
  `Goal.artifacts_run` is derived from the progress log; both guards have knobs.
- The entity is told: the decision prompt says a step "has to be RUN", and the
  goal section separates artifacts from the ones that ran. `prometheus analyze`
  counts `goals.actions_withheld` / `artifacts_run` / `progress_restatements`;
  the Observer's Goals panel marks artifacts that ran.
- `tests/test_doing_vs_describing.py` (85 tests, incl. both done-when sequences
  end to end); suite is 1135 green.

### Phase E — Memory and identity hygiene (F5, F6, F7) [STATUS: COMPLETE]

1. Identity reflection validates mutations before applying: reject values
   that echo schema field descriptions, are placeholders, or are
   empty/whitespace; narrative updates must carry non-empty before/after
   in the event payload (Hard Constraint 5). A rejected mutation logs a
   distinct event with the rejected payload and reason. Identity
   reflection still fails loudly rather than falling back (Build Plan 1
   Phase 4 decision stands).
2. Working memory dedupes on add: a new item sufficiently similar
   (~0.8, config) to an existing item refreshes/boosts that item instead
   of duplicating it. Reuse the goal guard's Jaccard similarity — do not
   introduce a third similarity function into the codebase.
3. Drive retuning: curiosity must survive contact with reality; rest must
   not spiral. Retune decay/satisfaction defaults, validated by a mocked
   long-run test asserting no drive pins >0.9 or <0.05 for an entire
   simulated run. FLAG PROMINENTLY in DECISIONS.md: this changes measured
   mechanisms and is a version confound for cross-run comparisons, per
   docs/observations/README.md.

**Done when:** placeholder mutations are rejected with events; the
duplicate working-memory test passes; the long-run drive test passes;
DECISIONS.md carries the confound flag.

**State delta:**
- `core/identity.validate_identity_text` gates every mutation before it is applied
  (empty / too_short / placeholder / echoes_schema_hint / template_markup, the
  last measured against `IDENTITY_FIELD_HINTS` — now the one source the reflection
  prompt renders its example text from). Refusals are `identity.mutation_rejected`
  events carrying the payload, the reason and an unchanged before/after; reflection
  still raises rather than falling back; `narrative_updated` now carries a non-empty
  `detail`, and the narrative can never become empty.
- `WorkingMemory.add` merges an item ≥`memory.working_memory_dedupe_threshold`
  (0.8; >1.0 disables) similar to one held of the same `item_type`, refreshing it,
  taking the higher importance and counting `repeats`/`first_seen` into the snapshot;
  items under three content words are never merged; the loop drains each merge into
  a `memory.working_deduped` event.
- `core/similarity.py` is the one Jaccard — `goals.py` imports it back unchanged, and
  identity validation and working memory read the same callable.
- Drives retuned to wall-clock rebuild times (curiosity ~4min … rest ~17min),
  `rest.satisfaction_rate` 0.4→0.15, `ABOVE_THRESHOLD_RATE_FACTOR` 0.2→0.05, and a
  think-tick's curiosity payment is capped at its overshoot
  (`drives.thinking_curiosity_fraction`) — **a measured-mechanism change and a
  cross-run version confound, FLAGGED prominently in DECISIONS.md**.
- `prometheus analyze` gained `identity_rejections` and a `MemoryStats` section;
  `tests/test_memory_identity_hygiene.py` (99 tests, incl. a 3-scenario × 3-seed
  1200-tick drive simulation and a control proving the pre-Phase-E numbers fail it);
  suite is 1234 green.

### Phase F — Operational quality of life [STATUS: COMPLETE]

- Log rotation: each boot writes logs/events-<boot-timestamp>.jsonl.
  `prometheus analyze` accepts multiple files and/or a glob and merges
  chronologically (the operator's "run-003" file silently contained an
  entire night across 8 boots). Old single-file logs must remain
  analyzable (constraint 5).
- Suppress the onnxruntime thread-affinity stderr spam in containers by
  setting the ONNX session thread count explicitly where chromadb's
  embedding session is created if reachable from our code; otherwise
  document the workaround in OPERATIONS.md.
- Update the README implementation-status table and the roadmap for
  everything this plan changed.

**Done when:** two boots produce two log files; analyze merges them; the
README table is accurate per test_docs.py.

**State delta:**
- `events/logger.boot_log_path` derives `logs/events-<UTC stamp>.jsonl` per boot
  (`logging.rotate_per_boot`, default on; same-second boots get `-2`, the file is
  created at construction, direct `EventLogger(path)` still writes that path), and
  each file opens with a `log.opened` line carrying its own naming provenance —
  which is also how many boots share a *non*-rotated log.
- `analysis.analyze_files` / `resolve_log_paths` merge several files, a glob or a
  directory **by event timestamp**; `RunMeta.segments` is the per-boot breakdown,
  `covered_seconds` separates logging from downtime, and `seconds_per_tick` is
  pooled inside boots so gaps are not counted as ticking. One file behaves exactly
  as before (asserted); `prometheus analyze` defaults to `logs/events*.jsonl`.
- `memory/onnx_threads.configure_onnx_threads` presets `intra_op_num_threads`
  (`memory.onnx_intra_op_threads`, default 1) before ChromaDB builds its embedding
  session, so ORT writes no affinity plan and no per-thread stderr warnings; loud,
  reversible, and covered by a test driving the real ChromaDB class.
- Docs: OPERATIONS.md §6 watchdog follows the newest logs (+ the upgrade hazard),
  §7 documents rotation, new §11 documents the onnx workaround; README status
  table, "Analysing a run", roadmap and test counts updated; `test_docs.py` now
  pins the rotation default and every Build Plan 2 phase's artifact.
- `tests/test_operational_qol.py` (58 tests, incl. two real boots leaving two logs
  that analyze then merges); suite is 1296 green.

## Engineering norms

Identical to docs/BUILD_PLAN.md: observability parity for every new
mechanism, tests with mocked LLMs, type hints and pydantic consistency,
config knobs documented in config.example.yaml, clean commits, small bugs
fixed in place and noted, larger ones raised in DECISIONS.md.

## Explicitly out of scope — do not build

- Multi-agent anything.
- The System-1 router from docs/FUTURE_ARCHITECTURE.md.
- New tools that expand the entity's reach; any containment change.
- Emotion-system redesign beyond the withheld-vs-chosen-rest appraisal
  distinction in Phase C and the drive retuning in Phase E.

## Definition of done for the whole plan

From a fresh clone: tests green; a directive sent through chat becomes a
selected goal with provenance; an arg-downgrade explains itself on the
next tick; a rate-limited entity knows it was braked; writing an essay
about a task no longer completes the task or feeds competence;
placeholder identity mutations are impossible; duplicate thoughts do not
accumulate; no drive flatlines; logs rotate per boot and analyze merges
them. The one-line test of success: the operator can tell the entity to
do a concrete thing, and the log shows a user_directive goal being
pursued with real tool executions — not documented, done.
