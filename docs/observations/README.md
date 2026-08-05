# Run observations — the v1 architecture, and how to read it honestly

This directory holds writeups of real Prometheus runs: what the entity did over
hours of autonomous operation, and what its drive dynamics looked like while it
did. Five such writeups — **runs 2, 3, 4, 5 and 7** — are to be added here by
the operator, from measurements taken during the v1 architecture's live runs.

**Nothing in this directory may be invented.** No numbers, no findings, no
"representative" examples, no reconstructed plots. A paper appears here when
the operator supplies it, measured from a real run's logs. Beyond the papers
listed below, this README is the only file here, and it is a specification,
not a summary: it defines the header every paper must carry, the epistemic
status every finding must be labelled with, and the three artifact checks a
paper must survive before it belongs in this directory.

---

## Papers

- **001 — [The Say–Do Gap: an autonomous entity that described work instead
  of doing it](2026-08-say-do-gap.md)** (August 2026). Instrumented runs
  001–004 of the post-build-plan architecture (commits `4742c32` → `c6e268b`):
  the entity satisfied its drives by describing work rather than doing it;
  the three-cause diagnosis, the Build Plan 2 fix, and the live verification.

The archived analyzer reports, raw event logs and verification artifacts the
papers cite live in [`data/`](data/). The five v1 writeups named above are
still pending; paper 001 documents the later, instrumented architecture and
follows the same evidence discipline.

---

## Why an audit exists at all

The architecture was built in layers, and for a long stretch of its life
several of those layers were written but not connected. The baseline audit in
`docs/BUILD_PLAN.md` (pinned to commit `53567e2c`) verified that at that
commit: identity mutation methods had zero callers, semantic memory had no
reader, mood-congruent retrieval computed a boost nothing used, dreams were
string concatenation, and the circuit breaker injected a hardcoded search
query as a stand-in for a goal system that did not exist.

That is the hazard this directory exists to manage. A run observed on that
code could produce a perfectly real measurement and a completely wrong
explanation of it — because the pathway the explanation assumed was not wired.
The measurement is still worth publishing. The interpretation has to be
audited against the code that actually ran.

So every finding in every paper here carries an epistemic status, and every
paper carries the commit hash of the code its run executed on.

---

## What "v1 architecture" means

The five runs predate the build plan's phases. Read them as **baseline
documents**: they describe the entity as it was before goals, persistence, the
background mind, the remote two-endpoint inference topology and the safety
rails existed.

At the v1 baseline the entity had drives, emotions, working and episodic
memory, the consciousness loop with its circuit breaker, thought dampening,
failed- and repeated-command tracking, and tool use. It did **not** have:

- a goal layer (wanting had no object; retrieval queried drive telemetry),
- self-state persistence (every restart was a cold boot),
- a background mind (no LLM-composed dreams, no semantic consolidation, no
  identity reflection — identity never changed),
- an action rate limiter or kill file.

Any finding from those runs about "what the entity wanted", "what it
remembered across sessions", or "how its identity developed" is therefore a
finding about mechanisms that did not exist in the form the phrasing implies.
Say so in the paper. That is what the `artifact-corrected` status is for.

---

## Required header

Every paper starts with this block, filled in. A paper without it is not
included.

```yaml
---
run: 7                            # which run this documents
commit: <full 40-char hash>       # the code the run EXECUTED on, not the code today
date: YYYY-MM-DD                  # when the run happened (UTC)
duration_hours: <float>           # wall-clock, from the event log
model: <model id served>          # e.g. the local model the run used
event_log: <path or archive id>   # where the JSONL this paper cites lives
architecture: v1                  # v1 = pre-Phase-1 baseline
findings:                         # one entry per numbered finding in the paper
  - id: F1
    claim: "<one sentence>"
    status: mechanism-verified    # mechanism-verified | behavioral | artifact-corrected
    evidence: "<what in the log supports it>"
---
```

`commit` is the load-bearing field. Without it a reader cannot tell which
wires existed when the number was measured, and every other check below
becomes impossible to perform.

---

## The epistemic taxonomy

Every finding gets exactly one of these three statuses.

### `mechanism-verified`

The number reflects a **hardcoded pathway operating as designed** — a satisfy
table, a heuristic, a forced action, a threshold, a cooldown. The measurement
is real and the mechanism is real; what it is not is emergent.

Publish these as **engineering validation of the drive dynamics**: the loop
does what the tuning says it should. Do not present them as the entity
choosing, preferring, or discovering anything.

> Required evidence: the code path, cited by file and function at the paper's
> pinned commit, plus the log lines showing it firing.

### `behavioral`

The causal pathway **routes through the LLM's choice under architectural
pressure**. The drives created the conditions; the model chose the response.
This is the interesting category, and it is the one that needs the most
evidence.

> Required evidence: `parse_path` from the tick logs. A behavioral claim rests
> only on decisions with `parse_path="structured"` — the ones the model
> actually produced. Decisions carrying `circuit_breaker_forced`, `heuristic`,
> `cooldown_redirect`, `cooldown_wait`, `intent_followup` or
> `rate_limited_rest` are hardcoded pathways and cannot support a behavioral
> claim; if they are in the window being described, report their share.

A finding whose supporting ticks are mostly forced actions is a
`mechanism-verified` finding about the circuit breaker, however it reads.

### `artifact-corrected`

The original interpretation **attributed causation through a wire that did not
exist at that commit**. These findings stay in the paper — deleting them
hides the correction — and are presented in two parts:

1. **As originally read:** the claim as it was first written, verbatim.
2. **Corrected reading:** what the number actually measures, given the code at
   the pinned commit, with the missing wire named.

The measurement itself is usually still good. It is the arrow between two
things that was wrong.

---

## Three cross-cutting artifact checks

Every paper must state that it has been checked against all three. Each has
bitten this codebase already.

### 1. Version confound

**A cross-run comparison is valid only if the measured mechanism did not
change between the two pinned commits.** These runs happened while the code
was being actively developed; satisfaction rates, thresholds, the cooldown and
the breaker all moved. "Run 5 was more exploratory than run 3" is not a finding
if the novelty satisfaction rate changed in between — it is a changelog entry.

> To check: diff the two commits over the subsystem the comparison depends on.
> If anything in the measured path changed, either drop the comparison or state
> the change and what it does to the number.

### 2. Tick-rate coupling

**Temporal findings must be restated in wall-clock seconds, not ticks.** The
loop's cadence is adaptive — it interpolates between `min_tick_rate` and
`max_tick_rate` by arousal — so a tick is not a unit of time. "Curiosity peaked
every 40 ticks" describes different intervals in an aroused run and a resting
one, and a tuning change to the cadence silently rescales every such claim.

> To check: convert with the run's own timing. `prometheus analyze` reports
> `seconds_per_tick` for the run and gives every drive trajectory in seconds
> since run start.

### 3. Bucket boundaries

**Mood findings must report continuous valence and arousal, not threshold-cut
labels.** The loop's mood strings ("contemplative", "anxious", "frustrated")
are cut from continuous PAD values at fixed boundaries. A run that hovers at
valence 0.09 versus 0.11 crosses a label boundary while barely moving, and a
finding phrased in labels turns that non-event into a mood shift.

> To check: report mean, median, standard deviation and range of the raw
> values. Labels may appear alongside as a summary; they may not be the
> measurement. `prometheus analyze` prints the continuous statistics first and
> the label distribution second, deliberately.

---

## Producing the evidence

Run the analysis over the run's own event log — or logs: each boot writes its
own `logs/events-<UTC stamp>.jsonl`, and the analyzer merges several files, a
glob or a directory chronologically into one report.

```bash
prometheus analyze                              # the run report (logs/events*.jsonl)
prometheus analyze --json                       # machine-readable, for tables
prometheus analyze --since 2h                   # a window inside the run
prometheus analyze run-003/                     # an archived night, however many boots
```

A paper's header must name every log its numbers came from, because a merged
report is only one run if the files really are one run's boots. The report's
`LOGS MERGED` section lists them with their ticks and spans, and cadence is
pooled within boots rather than across the gaps between them — a merged
`seconds_per_tick` that included downtime would be a tick-rate artifact of
exactly the kind this document warns about.

It reports, per run: decision counts by `parse_path` and the forced-action
rate (the evidence a `behavioral` status needs), goal-tagged versus untagged
decisions, drive trajectories in wall-clock seconds, continuous
valence/arousal/dominance statistics with the label distribution reported
separately, tool frequency and failure rates, and background-mind and
identity-mutation counts. The same computations are importable from
`prometheus.analysis`, so a paper's tables and the host watchdog's anomaly
checks come from one implementation.

Note for the v1 runs specifically: logs from that era predate several fields
(`goal_id`, `tool_success`, the background and safety events). The analysis
degrades honestly — absent statistics are reported as absent rather than as
zero, and the warnings section names what was missing.

---

## Inclusion checklist

A paper belongs in this directory when all of the following are true:

- [ ] The header block is present and complete, with a full commit hash.
- [ ] Every finding has one of the three statuses, and the evidence each
      status requires.
- [ ] Every behavioral claim cites `parse_path` evidence and reports the
      forced-action rate over its window.
- [ ] Every temporal claim is in wall-clock seconds.
- [ ] Every mood claim reports continuous valence/arousal.
- [ ] Every cross-run comparison names the two commits and confirms the
      measured mechanism is unchanged between them.
- [ ] Original interpretations that were corrected are shown alongside the
      correction, not silently removed.
- [ ] Every number in the paper is reproducible from the cited event log.

Suggested filename: `run-07-<short-topic>.md`.

---

## What this framework is for

The project's thesis is that the easy problems of consciousness are
engineerable, and that solving enough of them well enough changes what the
interesting question is. That argument only works if the evidence is stated at
the strength it actually has. A drive curve that turns out to be a satisfy
table doing exactly what it was told is a good result about a well-tuned
mechanism, and a bad result about emergence — and calling it the second is how
a project like this stops being able to tell the difference.

The taxonomy is not a disclaimer. It is what makes the `behavioral` findings
mean something when they appear.
