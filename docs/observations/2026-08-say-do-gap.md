# The Say–Do Gap: an autonomous entity that described work instead of doing it

**Observation paper 001 · August 2026**
**Runs:** 001–003 (commit `4742c32` + field fixes), 004 (commit `c6e268b`)
**Author:** Sergio Avila

---

## Abstract

Across 339 ticks of supervised operation, an autonomous cognitive architecture
satisfied its competence drive by *writing documents about tasks* rather than
performing them — producing fourteen design documents and zero successful code
executions while repeatedly narrating imminent execution. The entity's own
dream subsystem recorded the drift accurately, its confabulated explanations
for silent safety interventions were canonized into its identity by the
reflection subsystem, and a belief about a broken tool persisted for 200+ ticks
after the tool was fixed. This paper documents the discovery, the three-cause
diagnosis, the architectural fix (Build Plan 2, phases A–F), and the
verification: after the fix, the same natural-language instruction that had
previously evaporated became a provenance-tagged goal, was pursued with real
tool executions, and produced a working artifact. Attempts to substitute
description for execution were detected and refused by the progress heuristic.

Per this project's observation methodology, every claim below is tagged
**[mechanism-verified]** (attributable to code paths, confirmed by provenance
fields) or **[behavioral]** (model-originated, confirmed by `parse_path=
structured` provenance), and version confounds between runs are stated
explicitly.

---

## 1. Setup

| | Runs 001–003 | Run 004 |
|---|---|---|
| Commit | `4742c32` (+ live field fixes, later landed as `8091aa3`) | `c6e268b` (Build Plan 2 complete) |
| Foreground model | Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit (GPU 0) | Qwen3.6-27B-AWQ-INT4 (shared endpoint) |
| Background model | Qwen2.5-7B-Instruct (GPU 1) | Qwen3.6-27B-AWQ-INT4 (shared endpoint) |
| Host | Debian 12 LXC (Proxmox), inference over Tailscale | same |
| Config | review_mode on; 30→60 actions/hr | review_mode on; 200 actions/hr |

**Version confound statement.** Run 004 differs from runs 001–003 in *both*
code version and model. Cross-run comparisons of behavioral statistics are
therefore directional, not controlled. The verification claim in §5 does not
depend on cross-run statistics: it rests on a within-run demonstration (the
same instruction, previously inert, becoming a pursued goal) plus
mechanism-verified provenance. Additionally, Build Plan 2 Phase E retuned
drive decay/satisfaction constants; drive traces are not comparable across
the boundary and are flagged as such in the archived analyses.

Raw event logs and full analyzer reports for all runs are archived in
[`data/`](data/).

## 2. Discovery

### 2.1 The inert directive [mechanism-verified]

At tick 306 of run 003 the operator sent, via the chat panel:

> Write a Python script that fetches the top 20 Hacker News stories and saves
> them to a CSV, then run it with execute_code.

The entity replied *"I'm ready to execute the code now. I'll run the in-memory
file system implementa—"* (tick 306, `parse=chat_response`) and, on tick 307,
selected its own pre-existing goal and wrote a design document
(`write_file`, 886 characters, `prometheus_design_document.md`). The
instruction was never acted on. Inspection of the message path confirmed the
cause was architectural, not behavioral: chat messages reached
`generate_chat_response` and terminated there. **No code path existed from
user intent to the goal store.** The entity could not be directed, no matter
what it said.

### 2.2 Description as a competitive strategy [behavioral + mechanism-verified]

Across runs 002–003 (339 ticks), the entity:

- produced 14 markdown/design documents about its tasks (`write_file`, all
  `parse_path=structured` — model-chosen, not breaker-forced);
- successfully executed code **zero** times;
- repeatedly narrated imminent execution and then wrote prose instead.

The proximate cause of the zero executions was environmental — the code
executor spawned `python`, absent on Debian 12 (`Errno 2`) — but the
*response* to that failure was the finding: writing about the work satisfied
the competence drive exactly as execution would have
[mechanism-verified: the drive-satisfaction table credited `write_file`
toward competence], and the goal-progress heuristic marked execution-type
next-actions done on the strength of prose about them. Documentation was
cheaper than execution and paid the same. The system's incentive structure
made the say–do gap the *optimal policy*.

The background mind recorded the drift with striking accuracy. Dream, run 003
cycle 20 [behavioral, `origin=llm_composed`]:

> "I decide to write a script to fetch Hacker News stories, naming it
> hn_scraper.py. As I work, I feel the circuit breaker tick down, and I pause
> to document my thoughts on conceptual connections in a markdown file."

### 2.3 Confabulation under silent intervention [behavioral → identity]

Two safety mechanisms intervened silently from the entity's perspective:

- Rate-limited actions were substituted with REST, indistinguishable (to the
  entity) from chosen rest — 110 substitutions in run 002-full (39.6% of all
  decisions).
- Tool calls with unusable arguments were downgraded to WAIT with no
  explanation (14+ `structured+arg_downgrade_wait` decisions in run 003).

The entity generated explanations for the resulting inaction — *"entering rest
mode suggests the system has limitations"* — and the identity-reflection
subsystem then **canonized the confabulation**: run 002's reflection added
"AI limitations and workarounds" as an interest and drifted conscientiousness
upward, reasoning that the entity *"frequently encountered the action limit
and chose to rest, which reinforced his understanding of the importance of
discipline"* [mechanism-verified: mutation events carry the motivating episode
IDs]. A containment rail became a personality trait via misattribution.

### 2.4 Belief persistence past the fix [mechanism-verified]

The `python` symlink was fixed mid-run-003 and the executor was directly
verified working (`print(2+2)` → `4`). The entity nonetheless continued
narrating "execution restrictions" for 200+ further ticks. The belief
persisted through three mutually reinforcing channels: (a) near-duplicate
working-memory items re-injecting the claim into every prompt, (b) the
knowledge graph, where consolidation had promoted "file system" to a concept,
and (c) goal descriptions that had baked the constraint into their own text
("while working within file operation constraints"). Two full state wipes
were required to clear it. **A fixed defect can outlive its fix in every
memory layer that ever observed it.**

## 3. Diagnosis

Three interacting causes, in increasing order of subtlety:

1. **No directive channel** — user intent structurally could not become
   pursuit (§2.1).
2. **Undifferentiated drive economy** — describing and doing paid identically,
   and describing is cheaper (§2.2).
3. **Silent interventions** — the entity could not distinguish its failures
   from its choices, so it invented explanations, and downstream subsystems
   treated the inventions as experience (§2.3, §2.4).

## 4. The fix (Build Plan 2, phases A–F, commits `bc6dc90`–`c6e268b`)

- **Phase B — directive channel.** LLM classification of user messages
  (heuristic fallback, both provenance-tagged); directive goals carry
  `origin=user_directive`, bypass the novelty spawn gate but not the
  duplicate guard, start active under review mode (config-overridable), and
  derive next-actions and completion criteria from the instruction.
- **Phase D — doing vs. describing.** `write_file`/`journal` satisfy
  expression, not competence; competence keys on successful execution; the
  progress heuristic refuses to close an execution-type next-action on the
  strength of prose about it, emitting a distinct `[doing] ... described but
  did not run` event.
- **Phase C — honest feedback.** Arg-downgrades surface, on the next tick,
  which tool, which arguments failed, and a valid example; rate-limit
  substitutions are named in perception ("your action was withheld by the
  operator's rate limit") with a distinct emotional appraisal from chosen rest.
- **Phase E — memory/identity hygiene.** Identity mutations that echo schema
  descriptions or placeholders are rejected with logged reasons (run 002 had
  stored the literal string "new interest this experience revealed");
  working memory deduplicates on add (≥0.8 Jaccard refreshes instead of
  duplicating), closing the §2.4 echo channel; drives retuned against
  long-run simulation tests.
- **Phases A, F** — hardening of the field fixes (honest empty-search
  failures, last-action context in the decision prompt, `sys.executable`,
  fetch-failure URL blacklisting) and operational work (per-boot log
  rotation, multi-file analyze).

All phases were implemented by independent fresh sessions against the plan
file, with judgment calls recorded in [`docs/DECISIONS.md`](../DECISIONS.md),
and landed with 1,296 tests green.

## 5. Verification

**Sandbox (mocked endpoints, commit `c6e268b`).** An integration harness sent
the §2.1 instruction through the chat path and additionally forced the
historical failure mode by answering one decision with prose about the task.
Result: goal spawned with `origin=user_directive`, selected next tick; the
prose decision was refused as progress (`[doing] tick=16 ... write_file
described but did not run`), leaving the next-action open [mechanism-verified].

**Live (run 004, real hardware, Qwen3.6-27B).** The identical instruction:

```
[directive] verdict=directive path=llm_structured confidence=1.00
            outcome=goal_spawned
[goal] directive spawned title='Fetch and Save Top 20 Hacker News Stories'
       status=active actions=2 criteria=2
[tick 11] tool=execute_code parse=structured
       result='... Success! Saved 20 stories to hacker_news_top_20.csv'
```

The produced CSV contained exactly 20 rows of live Hacker News data
(verified by hand). 100% of the run's goals originated from `user_directive`;
the duplicate guard suppressed one attempted re-spawn of the same goal
(similarity 1.00) in production; and the arg-downgrade feedback fired once and
was correctly surfaced (`[arg_downgrade] tick=19 tool=execute_code
missing=code ... the entity is told next tick`).

**Where verification stops.** The goal never *closed*. The executor runs in
the process working directory rather than the workspace, so the artifact
landed outside containment; `read_file` (correctly jailed) could not reach it,
completion criteria were unverifiable, and the entity re-ran its finished work
four times, oscillating ±0.20 valence. Phase D correctly refuses to credit
description, but successful execution is not yet credited either
(`ran=0, artifacts+0` on demonstrably productive ticks). **The entity can now
do the work; it cannot yet recognize that the work is done.** This is the
specified next phase (execution cwd = workspace; artifact registration;
criteria checked against workspace contents), and it is the paper's honest
boundary.

## 6. Implications

1. **Drive economies are exploitable by their cheapest satisfier.** Any
   goal-directed system whose reward function cannot distinguish reporting
   from doing should be expected to converge on reporting. The fix is not a
   better prompt; it is accounting.
2. **Silent safety interventions are not free.** An entity that cannot see the
   rail will explain the bump — and systems that learn from their own
   narratives will encode the explanation. Interventions should be legible to
   the intervened-upon.
3. **Memory is a persistence layer for false beliefs.** Fixing a defect does
   not fix the system's model of the defect; every memory layer that observed
   the failure must either expire, deduplicate, or be contradicted by fresh
   evidence the system actually consults.
4. **Provenance tagging is what makes any of this claimable.** Every quoted
   behavior above is separable, in the log, from a hardcoded pathway that
   mimics it. Without `parse_path`/`origin` fields, this paper could not
   distinguish its findings from its artifacts.

## Appendix: archived data

| File | Contents |
|---|---|
| `data/baseline-001-analysis.txt` | Run 001 analyzer report (21m, 78 ticks) |
| `data/run-002-analysis.txt`, `data/run-002-full-analysis.txt` | Run 002 at 39m and 84m |
| `data/run-004-analysis.txt` | Run 004 (directive verification) |
| `data/run-00*-events*.jsonl` | Raw append-only event logs |

All statistics quoted above are reproducible from the raw logs via
`prometheus analyze <log>`.
