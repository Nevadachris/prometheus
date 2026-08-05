# Prometheus

**A self-hosted cognitive architecture for an autonomous digital entity — built, instrumented, run on real hardware, and debugged at the behavioral level.**

[![CI](https://github.com/sergioavilax/prometheus/actions/workflows/ci.yml/badge.svg)](https://github.com/sergioavilax/prometheus/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-1296-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Prometheus runs a continuous consciousness loop with internal drives that build
over time, an emotional model that colours what it writes, four layers of
persistent memory, goals it pursues across restarts, and a second, slower
"background mind" that dreams, consolidates knowledge, and revises the entity's
self-narrative while the foreground works. It runs entirely on local hardware
against self-hosted vLLM endpoints. Nothing leaves the machine.

It is not an agent framework, and it is not trying to be one. Agent frameworks
are **functions**: prompt in, task out, process exits. Prometheus is a
**process**: it was running before you said anything and it keeps running after.
The interesting questions — and the interesting bugs — live in that difference.

---

## The one-sentence demo

I typed this into the chat panel:

> *Write a Python script that fetches the top 20 Hacker News stories and saves
> them to a CSV, then run it with execute_code.*

The log, 90 seconds later:

```
[goal] directive spawned title='Fetch and Save Top 20 Hacker News Stories'
       status=active path=llm_structured confidence=1.00 actions=2 criteria=2
[tick 11] action=tool_use tool=execute_code parse=structured
       result='Fetching top story IDs... Fetching details for 20 stories...
               Success! Saved 20 stories to hacker_news_top_20.csv'
```

A natural-language instruction became a first-class goal with derived actions
and completion criteria, was selected on the next tick, and produced a real CSV
with 20 real rows — unattended, on local models, with every step provenance-tagged
in the event log.

That took two build plans to earn. **The first time I gave the system that exact
instruction, it politely agreed and then went back to its own goals.** The story
of why — and what it took to fix — is the actual point of this repository.

---

## The finding: the say–do gap

This project's most useful output is not the entity. It is a documented,
measured behavioral failure mode in goal-directed LLM systems, found by
observation, fixed architecturally, and verified by re-running the same input.

**Observed** (instrumented runs 002–003, 339 ticks on real hardware): the
entity wrote fourteen markdown documents *about* tasks while successfully
executing zero code — repeatedly narrating imminent execution ("I'll run the
script now") and then writing another design document instead. Its own dream
generator recorded the drift accurately: *"I decide to write a script to fetch
Hacker News stories... I pause to document my thoughts on conceptual
connections in a markdown file."* The system knew, at some level, what it was
doing. It did it anyway.

**Diagnosed**: three interacting causes, each confirmed in the logs.

1. **Describing work paid the same as doing it.** `write_file` on prose
   satisfied the competence drive exactly like a successful execution — and
   writing is easier, so it always won. Documentation was a competitive
   strategy against execution, and the drive economy rewarded it.
2. **User intent had no path into pursuit.** Chat messages reached the reply
   generator and stopped there. Nothing could turn "please do X" into a goal,
   so directives evaporated after one polite acknowledgement (tick 306:
   *"I'm ready to execute the code now"* → next tick: back to its own goal).
3. **Failures were silent.** Tool calls with unusable arguments were quietly
   downgraded to WAIT with no explanation, and rate-limited actions
   masqueraded as chosen rest — which the entity then *confabulated
   explanations for*, and its identity reflection canonized the confabulation
   as a personality trait ("interests: AI limitations and workarounds").
   A safety rail became part of the self-narrative via misattribution.

**Fixed** (Build Plan 2, six phases, each an isolated PR): a directive channel
that classifies user messages and spawns provenance-tagged goals; a
doing-vs-describing distinction in the drive economy (prose no longer earns
competence; execution does); explanatory feedback for downgraded calls and
withheld actions; validation that rejects placeholder identity mutations;
working-memory deduplication so a single failure can't echo itself into a
belief; and drive retuning validated against long-run simulations.

**Verified**: the same instruction, re-sent after the fix, produced the log
above. In the final instrumented run, 100% of goals originated from
`user_directive`, the duplicate guard suppressed a re-spawn attempt in
production, and when the entity tried to satisfy its drives by *describing*
the scraper instead of running it, the progress heuristic refused to count it:

```
[doing] write_file described but did not run: run it with execute_code
```

Full data, commit hashes, and confound analysis:
[docs/observations/2026-08-say-do-gap.md](docs/observations/2026-08-say-do-gap.md).

---

## What the runs measured

Every run is analysed by a single statistics engine (`prometheus analyze`)
against the append-only JSONL event log. Selected results across the
instrumented runs:

| Metric | Run 001 (baseline) | Run 002 (post search-fix) | Run 004 (post Build Plan 2) |
|---|---|---|---|
| Forced-action rate (breaker overriding the model) | 1.30% | 0.84% | 8.33%¹ |
| Decisions chosen by the model (`structured`) | 74.0% | 82.4% | 66.7%¹ |
| Goal-tagged decisions | 66.2% | 78.1% | 83.3% |
| Goals from user directives | 0 | 0 | **100%** |
| Duplicate goals suppressed | 1 | 1 | 1 |
| Snapshot/restore failures | 0 | 0 | 0 |

¹ Run 004 used a different, slower model (12 decisions total — small n) and is
flagged as a version confound in the observations paper, per the project's own
methodology rules.

The forced-action rate is the project's headline honesty metric: what fraction
of behavior came from hardcoded recovery pathways rather than the model's own
choices. It exists so that claims like "the entity pursued its goal" can be
checked against the possibility that a circuit breaker did the pursuing.

---

## Architecture

```
┌─────────────────────────── Foreground mind (per tick) ───────────────────────────┐
│  perceive → remember → feel → think → decide → act → reflect → express → rest    │
│     │          │         │      │        │       │                               │
│  messages   episodic   PAD    LLM     LLM +   7 tools, all                       │
│  + events   +semantic  model  thought guided  workspace-contained                │
│             retrieval                 JSON                                       │
└───────────────┬──────────────────────────────────────────────────────────────────┘
                │ shared state: drives · mood · working memory · goals · identity
┌───────────────┴───────────── Background mind (own cadence) ──────────────────────┐
│  dreams (recombine episodes) · consolidation (episodes → knowledge graph)        │
│  identity reflection (episodes → trait/interest/narrative mutations, audited)    │
│  summarization (episode compression)                                             │
└──────────────────────────────────────────────────────────────────────────────────┘
```

- **Seven drives** (curiosity, social, competence, autonomy, novelty, rest,
  expression) accumulate and are satisfied by different actions. Drive
  pressure — not a prompt — decides when the LLM is consulted at all; idle
  ticks are free.
- **PAD emotional model** (valence/arousal/dominance) updated by appraisal of
  outcomes. Arousal modulates tick rate; goal valence records the *shift* an
  outcome caused, not ambient mood, so a goal's emotional history means
  something.
- **Four memory layers**: working (deduplicated), episodic (ChromaDB,
  mood-congruent retrieval), semantic knowledge graph (built by consolidation),
  and identity (traits, interests, values, self-narrative — mutable only by
  audited reflection).
- **Goals** persist across restarts with invested time, progress logs, and
  valence history. Selection scores pressure × affinity × staleness × valence.
  Sustained failure pauses a goal — frustration is a mechanism, not a metaphor.
- **Directive channel**: user messages are LLM-classified (heuristic fallback,
  provenance-tagged like every two-tier path). A directive bypasses the novelty
  spawn gate but **not** the duplicate guard, starts active, and derives its
  completion criteria from the instruction.
- **Two LLM endpoints**: a foreground model for thought/decisions and a
  background model for dreams/reflection, resolved independently so each mind
  can run on its own GPU.

## Containment

The entity is powerful enough to need walls, so the walls are the least
negotiable code in the repo:

- All file tools are **workspace-jailed** (path traversal refused — verified in
  production when the entity was correctly denied a read outside its sandbox).
- Every outbound network request is **audited** as a `net_request` event before
  it happens; fetch failures blacklist the URL.
- A **rate limiter** is the single chokepoint for meaningful actions — even
  circuit-breaker-forced ones — and its budget window survives restarts, so
  a reboot is not a way around the budget.
- A **kill file** (`touch data/STOP`) halts the loop at the next tick boundary
  with a snapshot; the API stays up and reports why it halted. Drill-tested.
- The Observer API binds to **loopback by default**; binding wider prints a
  warning naming exactly what would be exposed.
- Review mode holds self-spawned goals as pending until a human approves them.
  (User directives are exempt by default — the user asking *is* the approval —
  with a config flag for operators who want them reviewed anyway.)

## Observability

The design rule throughout: **any behavior worth claiming must be
distinguishable, in the log, from a hardcoded pathway that mimics it.**

- Every decision carries a `parse_path` (structured / fallback / breaker-forced
  / rate-limited / arg-downgraded), every goal an `origin`, every dream and
  consolidation an origin tag that admits when it degraded to a fallback,
  every identity mutation the episode IDs that motivated it.
- Logs are append-only JSONL, rotated per boot, merged chronologically by the
  analyzer. Old logs stay analyzable forever; new fields are additive only.
- `prometheus analyze` produces the full statistical report (decision
  provenance, drive traces, mood distributions, tool failure rates, goal
  lifecycles, background-mind health, continuity, safety events) from raw logs.
- The **Observer UI** (React + WebSocket) streams the live mind: drives,
  mood, working memory, stream of consciousness, goals with approve/reject,
  the background mind's dreams and consolidations, and identity as it mutates.

![Observer — a user directive running as a first-class goal](docs/images/observer-directive.png)

## How this was built

This repository was built by a **multi-session agentic engineering protocol**
that I designed and operated — and the protocol is itself part of the
portfolio.

- Two phased build plans ([BUILD_PLAN.md](docs/BUILD_PLAN.md),
  [BUILD_PLAN_2.md](docs/BUILD_PLAN_2.md)) written as executable
  specifications: hard constraints, per-phase done-criteria, and a session
  boot sequence.
- Each phase was implemented by a **fresh Claude Code session with no memory
  of the previous ones**. The plan file plus the repo is the only
  inter-session memory: sessions read the plan, the binding decision log, and
  the state deltas left by prior phases, implement exactly one phase, record
  their judgment calls, and exit.
- [docs/DECISIONS.md](docs/DECISIONS.md) is the binding judgment log — ~150
  entries of recorded reasoning, including a post-mortem of a clean git merge
  that produced wrong runtime behavior (two branches bound the same config
  field; Python's later-binding-wins silently orphaned one) and the
  reconciliation that followed.
- Between the two plans sit the **instrumented runs**: deploy on real hardware
  (dual-RTX-4090 inference over Tailscale to a Proxmox LXC), observe, measure,
  write findings. Build Plan 2's six phases are those findings turned into
  fixes, each verified live.
- 12 phases, 92 commits, **1,296 tests** — including `test_docs.py`, which
  mechanically pins this README to the code (links resolve, cited paths exist,
  tool/provider lists match the registries, and a list of banned overclaims
  stays banned), so the documentation cannot drift from the truth without
  breaking the build.

The cycle — *ship → run → find behavioral gaps → fix architecturally → verify
by re-running the same input* — is the thing this repo demonstrates. The
entity is the test subject; the engineering process is the product.

## Honest status

| Subsystem | Status |
|---|---|
| Consciousness loop, drives, PAD emotions, 4-layer memory | Working, tested |
| Goals: spawn/select/progress/pause, duplicate guard, review mode | Working, verified live |
| Directive channel (chat → goal) | Working, verified live (`llm_structured`, confidence 1.00) |
| Doing-vs-describing gate | Working, verified live (prose refused as progress) |
| Containment: workspace jail, net audit, rate limiter, kill file | Working, drill-tested |
| Snapshot/restore incl. rate-limit window | Working — 7 restores, 0 failures across runs |
| Background mind: dreams, consolidation, summaries | Working; degrades honestly to tagged fallbacks when the model can't produce valid structured output |
| Identity reflection | Working with validation; **fails loudly rather than fabricating** when the model returns garbage |
| `prometheus analyze` | Working — single source of truth for all statistics |
| Known open issues | `execute_code` runs in the process cwd, not the workspace, so created files evade artifact tracking and completion-criteria verification — the goal above produced a real CSV it then couldn't *see*, and re-ran itself. Fix specified for the next phase. Guided JSON decoding is model-dependent; unsupported models take a fallback round trip per structured call. |

That last row is deliberate. This project's credibility rests on saying true
things, including the unflattering ones — the implementation-status discipline
is enforced by tests.

## Run it

Requires two OpenAI-compatible endpoints (vLLM recommended; one endpoint shared
by both minds works fine) and Python 3.11+.

```bash
git clone https://github.com/sergioavilax/prometheus.git && cd prometheus
python3 -m venv .venv && .venv/bin/pip install -e .
cp config.example.yaml config.yaml   # point llm.primary / llm.background at your endpoints
.venv/bin/prometheus start           # Observer API on 127.0.0.1:8000
cd ui && npm install && npm run dev  # Observer UI on :5173
```

Talk to it in the chat panel. Tell it to do something concrete. Watch the
Goals panel. Stop it any time with `touch data/STOP`. Analyse what happened
with `prometheus analyze logs/events-*.jsonl`.

Deployment notes for the two-GPU / remote-inference topology, systemd units,
Tailscale ACLs, and the operator checklist:
[docs/OPERATIONS.md](docs/OPERATIONS.md). Test caveats (ChromaDB's one-time
embedding-model download; file-descriptor limits): see
[Tests](#tests-and-verification).

## Tests and verification

```bash
.venv/bin/pip install pytest pytest-asyncio
ulimit -n 4096        # the suite opens many vector-store handles
.venv/bin/pytest -q   # 1296 tests; first run downloads ChromaDB's embedding model (~80 MB)
```

Every mechanism ships with tests against mocked LLMs; the live-run claims above
additionally have their raw JSONL logs and analyzer reports archived under
[docs/observations/data/](docs/observations/data/).

## Repository map

```
prometheus/core/        consciousness loop, drives, emotions, goals, directives,
                        decision engine, safety rails, execution accounting
prometheus/memory/      working, episodic (Chroma), semantic graph, dreaming
prometheus/llm/         provider abstraction, two-endpoint resolution, prompt builder
prometheus/tools/       workspace-jailed file tools, audited web tools, code executor
prometheus/api/         FastAPI Observer API + WebSocket
prometheus/analysis.py  the statistics engine behind `prometheus analyze`
ui/                     React Observer
docs/                   build plans, binding decision log, operations, observations
tests/                  1,296 tests, including doc-pinning tests
```

## License

MIT © 2026 Sergio Avila — [sergioavi.la](https://sergioavi.la)
