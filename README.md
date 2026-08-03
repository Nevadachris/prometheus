# 🧠 Prometheus

### A cognitive architecture for an autonomous digital entity

---

> *What if an AI didn't just respond — but wanted things, remembered them, and
> came back to them tomorrow?*

Prometheus is a self-hosted cognitive architecture. It runs a continuous loop
with internal drives that build over time, an emotional state that colours
everything it writes, persistent memory, goals it pursues across restarts, and
a second, slower mind that dreams and revises who it thinks it is while the
first one works.

It is not an agent framework. There is no task queue and nothing to assign.
You can talk to it, watch it, and stop it — but what it does next is decided by
what it currently wants.

---

## Contents

- [Why this exists](#why-this-exists)
- [The four signatures](#the-four-signatures)
- [Implementation status](#implementation-status)
- [Architecture](#architecture)
- [How one tick works](#how-one-tick-works)
- [The background mind](#the-background-mind)
- [Containment and safety](#containment-and-safety)
- [Watch it run](#watch-it-run)
- [Analysing a run](#analysing-a-run)
- [Run observations](#run-observations)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Roadmap](#roadmap)
- [Not built](#not-built)
- [License](#license)

---

## Why this exists

Prometheus began as a consciousness project, not an agent framework.

The operating thesis: the **hard problem** of consciousness — why there is
something it is like to be a system at all — is not solvable by writing code,
and probably not solvable at all. The **easy problems** are different. Why does
a system attend to one thing over another? How does it integrate memory,
affect and motivation into a single next action? How does a self persist across
interruptions and revise itself in light of what happened? Those are
engineering problems, and they can be built.

The bet is that if you solve enough of them well enough, "but is it REALLY
conscious?" stops being the interesting question — not because the answer
arrives, but because everything that made the question feel urgent turns out to
be one of the buildable parts.

That framing sets the standard this repo holds itself to. It is easy to write
software that *sounds* like it has an inner life; the system prompt used to
claim outright that the entity had "genuine inner experience", which is the one
thing the project cannot verify about itself. That claim is gone. What is left
is a list of mechanisms that either exist in the code or do not, and this
README's job is to tell you which.

---

## The four signatures

Four properties the architecture targets. Each status below is the honest
current state; grep the cited files and check.

### 1. Self-referential awareness — *mostly built*

> The internal monologue feeds forward into the next cognitive cycle rather
> than merely narrating it.

Each tick's thought enters working memory and shapes the next tick's prompts,
decision and — when a goal spawns — what the entity comes to want
(`core/consciousness.py`, `core/goals.py`). The thought in flight is saved in
the self-state snapshot, so a restart resumes mid-thought rather than waking up
empty (`core/self_state.py`).

The background mind closes a second, slower loop: its dreams re-enter working
memory, and the concepts it distils out of the entity's own experience are
surfaced back into later prompts (`core/background.py`,
`llm/prompt_builder.py`).

*Not there yet:* the entity has no representation of its own architecture. It
reasons with its state, not about it.

### 2. Temporal continuity — *built*

> Persistent memory plus a self-narrative connecting past to present across
> sessions.

Drives, emotions, identity, working memory, the tick counter, loop bookkeeping,
the conversation transcript and goal references all survive a restart, written
atomically to `data/self_state.json` and restored before the clock starts
(`core/self_state.py`). Goals live in SQLite (`data/goals.db`) and the
previously active goal shapes the first tick after reboot. A `kill -9`
mid-run is covered by a test that actually kills the process.

Identity mutates: background reflection adds interests and values, rewrites the
self-narrative and drifts Big Five traits (hard-capped per pass), so what
persists across a restart is a self that living has revised — not the one it
first booted with. Every mutation is a distinct JSONL event carrying
before/after values and the episode IDs that motivated it.

What may enter that self-model is checked first. A live run stored the interest
"new interest this experience revealed" and the value "new value" — the
reflection prompt's own example text handed back — and a placeholder in
identity is worse than no mutation at all: it persists into every later prompt,
snapshot and reflection as if the entity had discovered something about itself.
Mutations are now validated before they are applied, and a refusal is its own
`identity.mutation_rejected` event carrying the rejected text and the reason
(`core/identity.py`).

### 3. Valenced experience — *mostly built*

> Things matter to it; outcomes have stakes that change future behaviour.

The PAD model plus eight discrete emotions colours every prompt, and appraisal
runs on drives, message sentiment and action outcomes (`core/emotions.py`).
Outcome valence feeds back into pursuit: every tool outcome lands in the
serving goal's `valence_history`, which scales that goal's selection weight —
sustained frustration pauses a goal, repeated frustration abandons it, success
reinforces it (`core/goals.py`). Retrieval is mood-congruent: the same query
returns different memories in a good mood and a bad one.

*Not there yet:* emotional baselines do not themselves drift with long-term
experience, so the entity has moods but not a temperament that changes.

### 4. Intentionality — *built*

> It is curious ABOUT something, not just curious.

Drives select goals with objects — a title, open questions, next actions,
artifacts under `~/projects` — and the selected goal shapes the tick's thought
prompt, decision prompt and memory query. Even the circuit breaker, which
exists to break contemplation loops, now forces the goal's own top next action
instead of the hardcoded search query it used to inject. The background mind
reflects on goal progress, so what the entity pursues shapes what it comes to
know and who it becomes.

Wanting also has a second source now. Telling the entity to do something in
chat used to buy exactly one reply — the message reached the response
generator and nothing routed it into the goal store, so the entity could be
talked to but not directed. An instruction is now classified (LLM first, a
conservative heuristic second, the tier recorded on every event) and becomes a
goal with `origin=user_directive`: it skips the novelty gate the entity's own
wanting is paced by, keeps the duplicate guard, and carries a decaying
selection boost so it shapes the *next* tick rather than an eventual one.
Asking is not overriding — a directive goal competes with the entity's own
goals, it just starts loud.

And pursuit now distinguishes doing from describing. Writing a document about
a task used to satisfy the same competence drive as executing it, for a
fraction of the effort — so a 339-tick run produced fourteen markdown files
and zero executions while narrating imminent execution throughout. Writing now
pays expression; competence is paid for code that ran, with an extra increment
when the thing that ran is a file the entity built. A planned step that has to
be *run* stays open until something runs, and a document made of the goal's
own words back is recorded as writing rather than read as evidence. The entity
still writes — it is simply no longer paid for the task by describing it.

The headline metric: the **forced-action rate**, the fraction of decisions with
`parse_path=circuit_breaker_forced`. It is a number you can compute from any
run's log (`prometheus analyze`), and driving it toward zero is what "the
entity chose this" means here.

---

## Implementation status

Every subsystem this README mentions, and what is actually wired.

| Subsystem | Status | Where |
|---|---|---|
| Consciousness loop (adaptive tick rate) | **Built** | `core/consciousness.py` |
| Drive system — 7 drives, config-tunable, calibrated in wall-clock rebuild times | **Built** | `core/drives.py`, `config.py` |
| Emotional model — PAD + 8 discrete, appraisal | **Built** | `core/emotions.py` |
| Working memory (capacity-bounded, dedupes repeats on add) | **Built** | `memory/working.py`, `core/similarity.py` |
| Episodic memory (ChromaDB) + mood-congruent recall | **Built** | `memory/episodic.py` |
| Quiet embeddings in containers — the ONNX session's thread count is set explicitly, so onnxruntime writes no failed affinity plan to stderr | **Built** | `memory/onnx_threads.py` |
| Semantic memory (SQLite graph) — written *and* read | **Built** | `memory/semantic.py` |
| Dreaming — LLM-composed, stored as episodes | **Built** | `memory/dreaming.py` |
| Goal layer — selection, spawning, pause/abandon, review mode | **Built** | `core/goals.py` |
| Directive channel — user instructions become goals | **Built** | `core/directives.py`, `core/goals.py` |
| Self-state persistence (atomic, schema-versioned) | **Built** | `core/self_state.py` |
| Background mind — dreams, consolidation, identity, summaries | **Built** | `core/background.py` |
| Identity evolution (interests, values, narrative, trait drift), validated before it is applied | **Built** | `core/identity.py` + background |
| Circuit breaker, thought dampening, failed-action memory (commands and dead URLs) | **Built** | `core/consciousness.py` |
| Safety rails — rate limiter, kill file, egress audit | **Built** | `core/safety.py`, `tools/audit.py` |
| Honest feedback — a refused tool call and a rate-limited action explain themselves on the next tick | **Built** | `core/decision.py`, `core/safety.py`, `core/consciousness.py` |
| Doing vs. describing — writing pays expression, competence is paid for what ran, and a step that must be run does not close by being written about | **Built** | `core/execution.py`, `core/drives.py`, `core/goals.py` |
| LLM providers — anthropic, openai, openrouter, ollama, vllm | **Built** | `llm/` |
| Two-endpoint topology (foreground / background GPUs) | **Built** | `config.py`, `llm/vllm.py` |
| Tools — web_search, web_fetch, read_file, write_file, execute_code, journal, api_call, shell | **Built** | `tools/` |
| Chat with rolling conversation history | **Built** | `core/consciousness.py`, `core/thought.py` |
| JSONL event log (every subsystem, with provenance fields), one file per boot | **Built** | `events/logger.py` |
| Run analysis CLI (`prometheus analyze`) — merges a night of per-boot logs | **Built** | `analysis.py` |
| Observer UI — 8 panels, live over WebSocket | **Built** | `ui/` |
| Ebbinghaus forgetting curve over stored episodes | **Partial** — low-importance items are dropped at consolidation and old episodes are compressed by the background mind, but `ConsolidationEngine.apply_forgetting()` has no caller | `memory/consolidation.py` |
| Procedural memory ("how I do things") | **Not wired** — the class exists and is instantiated; nothing reads or writes it | `memory/procedural.py` |
| `consciousness.base_tick_rate` | **Not read** — cadence interpolates between `min_tick_rate` and `max_tick_rate` by arousal | `config.py` |
| Plugin loading from `plugins/` | **Not built** — `ToolRegistry.register()` is a Python call; there is no loader, manifest reader or `install-tool` command | `tools/registry.py` |
| Multi-agent / inter-entity communication | **Not built** — deliberately out of scope | — |
| Voice synthesis, image generation | **Not built** | — |

Everything marked *Not wired* / *Not built* is honest dead space, kept rather
than deleted, and recorded with reasoning in [docs/DECISIONS.md](docs/DECISIONS.md).

---

## Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                    THE OBSERVER (React + Vite)                │
│  Mind State · Stream · Goals · Chat · Background Mind ·        │
│  Memory · Activity · Identity        ← WebSocket + REST        │
└───────────────────────────┬───────────────────────────────────┘
                            │
┌───────────────────────────┴───────────────────────────────────┐
│                    PROMETHEUS CORE (Python)                   │
│                                                               │
│   FOREGROUND MIND (primary endpoint)                          │
│   ┌─────────────────────────────────────────────────────┐     │
│   │  Perceive → Appraise → Goals → Remember → Think →    │     │
│   │  Decide → Act → Reflect → Broadcast → Log → Persist  │     │
│   └───┬───────────────┬───────────────┬─────────────────┘     │
│       │               │               │                       │
│  ┌────┴─────┐  ┌──────┴─────┐  ┌──────┴──────┐  ┌──────────┐  │
│  │  DRIVES  │  │  EMOTIONS  │  │    GOALS    │  │  SAFETY  │  │
│  │ 7 drives │  │ PAD + 8    │  │ selection,  │  │ rate     │  │
│  │ decay,   │  │ discrete   │  │ spawning,   │  │ limiter, │  │
│  │ threshold│  │ appraisal  │  │ valence     │  │ kill file│  │
│  └──────────┘  └────────────┘  └─────────────┘  └──────────┘  │
│                                                               │
│   BACKGROUND MIND (secondary endpoint, own asyncio task)      │
│   ┌─────────────────────────────────────────────────────┐     │
│   │  dreams · semantic consolidation ·                  │     │
│   │  identity reflection · session summaries            │     │
│   └─────────────────────────────────────────────────────┘     │
│                                                               │
│  ┌──────────────┐ ┌───────────┐ ┌──────────┐ ┌─────────────┐  │
│  │   WORKING    │ │ EPISODIC  │ │ SEMANTIC │ │  SELF-STATE │  │
│  │   MEMORY     │ │ (ChromaDB)│ │ (SQLite) │ │   + GOALS   │  │
│  └──────────────┘ └───────────┘ └──────────┘ └─────────────┘  │
│                                                               │
│  EVENT BUS  →  JSONL EVENT LOG  →  `prometheus analyze`       │
└───────────────────────────────────────────────────────────────┘
                            │
              two OpenAI-compatible endpoints
              (vLLM on separate GPUs, over the tailnet)
```

The two minds are separate on purpose. A dream is a full generation on a local
30B model — tens of seconds — and the foreground loop must never wait for one.
The background mind gets its own endpoint, its own cadence and its own task,
and every phase of its cycle is individually failure-isolated: a background
crash cannot reach the loop.

---

## How one tick works

Most ticks are free. Drive decay, emotional decay and state broadcasting are
pure Python; the LLM only runs when a drive crosses its threshold, a message
arrives, or a tool result comes back. An idle entity ticks along at essentially
zero token cost.

When a tick does need to think:

1. **Perceive** — advance drives by elapsed time, drain the message queue,
   collect tool results, fold in warnings about recently failed and repeated
   commands.
2. **Appraise** — drive-to-emotion mapping, message sentiment, threshold-crossing
   arousal.
3. **Goals** — turn any instruction in this tick's messages into a goal
   (`origin=user_directive`), possibly spawn one from the previous monologue,
   then select the one that shapes this tick (drive pressure × goal-drive
   affinity × staleness × recent valence × a decaying boost for what the
   operator asked for).
4. **Remember** — query episodic memory with the *goal's* description and open
   questions (plus any new message), re-ranked by mood congruence. With no goal
   and no message, retrieval is skipped rather than run against telemetry.
5. **Think** — generate the internal monologue with the full cognitive state
   injected: identity, goal, knowledge-graph facts, emotions, drives, memories.
6. **Decide** — structured JSON decision, with a documented fallback chain.
   Every decision records a `parse_path` saying how it was produced. A call
   whose arguments fail validation is refused rather than run — and the next
   tick is told which tool, which parameters were missing, and what a valid
   call for that tool looks like.
7. **Act** — run the tool, send the message, or rest. Risky tools snapshot
   state first; meaningful actions are charged to the rate limiter, and an
   action the limiter refuses becomes a rest that says it was refused rather
   than one that looks chosen.
8. **Reflect** — satisfy drives by outcome, appraise the result, write goal
   progress and valence. Execution and documentation are paid differently:
   writing satisfies expression, competence is paid for code that ran, and a
   planned step that has to be *run* is not closed by a document describing it.
9. **Broadcast / log / persist** — WebSocket state to the Observer, a structured
   JSONL event, and a self-state snapshot every N ticks.

Every decision path leaves a greppable INFO line and a `parse_path`, so an
overnight run can be read live and analysed afterwards.

---

## The background mind

A second cognitive loop on its own cadence, with no tools and no network reach
beyond its own LLM endpoint. It is a mind, not an agent.

- **Dreams** — recomposes recent episodes into a dream with themes and
  insights, stored back as an episode so dreams become retrievable memories.
- **Semantic consolidation** — extracts concepts and relations from recent
  episodes into the knowledge graph, which the prompt builder then surfaces
  back into foreground prompts under "What You Know About This".
- **Identity reflection** — turns recent episodes and goal progress into
  interests, values, a revised self-narrative and small trait drift, capped per
  pass, each mutation citing its motivating episodes.
- **Session summaries** — compresses old episodes into summary episodes so
  retrieval stays sharp over long horizons, writing the originals into the
  event log before they go.

It never dreams about its own dreams: derived episodes are excluded from its
inputs, so it always works on lived experience.

---

## Containment and safety

The entity runs on its own machine and its inference is remote. Containment is
half in this repo and half in the host configuration:

**In the repo** — an action rate limiter (a configurable ceiling on meaningful
tool actions per rolling hour, enforced at one choke point that even the
circuit breaker passes through, and visible to the entity: a braked action is
reported as withheld rather than passing for a rest it chose); a kill file
(`touch data/STOP` snapshots state
and halts the loop and the background mind cleanly while the API stays up so
you can inspect it); and an outbound audit that emits a `net_request` event
with the full URL *before* every request any network tool makes.

The Observer API is **unauthenticated** — chat, goal approve/reject and
`POST /api/config` all act on the running entity — so `server.host` defaults to
`127.0.0.1`. Tunnel to it (`ssh -L 8000:127.0.0.1:8000 …`) rather than binding
an interface; if you must bind one, bind a single tailnet address behind the
ACL, never `0.0.0.0`. Startup warns loudly whenever the bind is not loopback.

**Outside the repo** — Tailscale ACLs, vLLM bound to the tailnet with API-key
auth, an SSH forced-command wrapper, snapshots, log shipping and a watchdog.
All of it is written down in **[docs/OPERATIONS.md](docs/OPERATIONS.md)**,
including the risk class this architecture creates: persistent goals make
prompt injection persistent, because a fetched page can seed a goal the entity
returns to tomorrow.

---

## Watch it run

```bash
git clone https://github.com/sergioavilax/prometheus.git
cd prometheus

python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"

cp config.example.yaml config.yaml     # then edit: provider, model, endpoints
prometheus start
```

In a second terminal:

```bash
cd ui
npm install
npm run dev          # http://localhost:5173, proxying /api and /ws to :8000
```

The Observer is where this project is meant to be experienced. It streams the
entity's state live over a WebSocket:

- **Mind State** — animated drive bars with threshold markers, PAD plot,
  discrete emotion intensities, heartbeat and adaptive tick rate
- **Stream of Consciousness** — the internal monologue as it happens
- **Goals** — the active goal with its open questions, next actions and
  artifacts; a valence sparkline per goal; a badge on every goal you asked for;
  approve/reject controls on pending goals when review mode is on
- **Background Mind** — dreams, consolidations and identity mutations
  streaming live, each mutation shown with the episode IDs that motivated it
- **Chat** — talk to it, or tell it what to do: an instruction becomes a
  goal it pursues, and the reply names the goal it just created
- **Memory**, **Activity**, **Identity** — episodic search, action log, and the
  self-model as it currently stands

Watching for real means leaving it running for hours. Set
`safety.max_actions_per_hour` for the night, decide whether
`goals.review_mode` should be on, and read [docs/OPERATIONS.md](docs/OPERATIONS.md)
first.

---

## Analysing a run

Every boot writes its own log — `logs/events-<UTC boot stamp>.jsonl` — so a
night of restarts leaves one file per run rather than one file that silently
contains all of them. `prometheus analyze` merges whatever you give it into one
report, using the same computations the host watchdog uses for its anomaly
checks, so there is one definition of "anomalous" rather than two:

```bash
prometheus analyze                          # every boot in logs/, merged
prometheus analyze logs/events-2026080*     # one evening of a longer archive
prometheus analyze logs/a.jsonl logs/b.jsonl --json
prometheus analyze --since 2h               # a window inside the run
```

Files are merged by event timestamp rather than by argument order, and the
report keeps a per-file breakdown, so the boots inside a night stay countable
instead of averaging into one long run — cadence is pooled *within* boots, so
the time the entity was down is never counted as time it spent ticking.

It reports decision counts by `parse_path` and the **forced-action rate**;
goal-tagged versus untagged decisions; drive trajectories in wall-clock seconds
with sparklines; continuous valence/arousal/dominance statistics (with mood
*labels* reported separately, because labels are threshold cuts and not the
measurement); tool frequency and failure rates; background-mind and
identity-mutation counts; continuity statistics (how often runs resumed versus
cold-booted); and the safety rails' activity. A log it cannot fully parse
degrades to warnings rather than exceptions, and a pre-rotation
`logs/events.jsonl` from an older run still analyses exactly as it did.

---

## Run observations

**[docs/observations/](docs/observations/)** is where writeups of real runs
live, together with the epistemic taxonomy each one is audited against before
inclusion: every finding is labelled `mechanism-verified` (a hardcoded pathway
working as designed), `behavioral` (the pathway routes through the model's
choice, evidenced by `parse_path`), or `artifact-corrected` (the original
reading attributed causation through a wire that did not exist at that commit).
Papers are pinned to the commit their run executed on, temporal findings are
restated in wall-clock seconds, and mood findings report continuous values.

Three visualisations from that era are kept in [docs/images/](docs/images/):

| File | What it is |
|---|---|
| `drive_state_analysis.png` | A snapshot of all seven drives at one moment — radar plus bar chart, novelty and curiosity pinned at 1.00 |
| `tension_dance.png` | An illustration of novelty-versus-rest tension. The legend carries real drive values; the curves are drawn sinusoids, not logged trajectories |
| `convergence_visualization.png` | An illustration of three drives "harmonizing", with a harmonic-resonance panel. Same caveat: decorative curves, not measurements |

Two of the three are illustrations rather than data, which is exactly the kind
of distinction the observations framework exists to keep straight. For real
trajectories, use `prometheus analyze`.

---

## Configuration

`config.example.yaml` documents every knob. The deployment the architecture is
built for is two vLLM endpoints on separate GPUs:

```yaml
llm:
  provider: vllm
  api_key: "${VLLM_API_KEY}"     # shared defaults live at this level
  temperature: 0.8
  decision_temperature: 0.2      # low temp for structured decisions
  timeout: 300.0

  primary:                       # foreground mind: thoughts, decisions, chat
    base_url: "http://<inference-host>:8000/v1"
    model: "your-foreground-model"

  background:                    # background mind: dreams, consolidation, identity
    base_url: "http://<inference-host>:8001/v1"
    model: "your-background-model"
```

Fields set at the top level are shared; each block overrides only what it
names, and an unset `background` block means the two minds share the primary
endpoint. Ollama, Anthropic, OpenAI and OpenRouter configurations are kept in
the example file as commented alternatives.

The other blocks worth knowing: `drives` (per-drive build-up rate, threshold,
satisfaction rate, weight — the rates are per second of wall clock, documented
as the time each drive takes to rebuild from nothing to urgent), `goals`
(`max_active_goals`, `review_mode`, frustration thresholds), `directives`
(`enabled`, `require_review`, `selection_boost`), `background` (cadence per
phase, `max_trait_drift`, `identity_echo_threshold`), `memory`
(`working_memory_capacity`, `working_memory_dedupe_threshold`), `persistence`
(snapshot interval, `fresh_start`), `safety` (`max_actions_per_hour`, kill
file) and `consciousness` (tick rate bounds, `chat_history_turns`).

---

## Project structure

```
prometheus/
├── prometheus/
│   ├── main.py              # CLI: `prometheus start`, `prometheus analyze`
│   ├── config.py            # pydantic config, endpoint resolution
│   ├── analysis.py          # run statistics (importable; the CLI is a wrapper)
│   ├── core/
│   │   ├── consciousness.py # the loop
│   │   ├── drives.py  emotions.py  identity.py
│   │   ├── goals.py         # the intentionality layer (SQLite)
│   │   ├── directives.py    # is this message an instruction? (F1)
│   │   ├── background.py    # the background mind
│   │   ├── self_state.py    # snapshot / restore
│   │   ├── safety.py        # rate limiter + kill file
│   │   ├── thought.py  decision.py
│   │   ├── execution.py     # doing vs. describing (F2)
│   │   ├── similarity.py    # one definition of "how alike is this text"
│   ├── memory/              # working, episodic, semantic, procedural,
│   │                        # consolidation, dreaming, onnx_threads
│   ├── llm/                 # base, anthropic, openai, openrouter, ollama,
│   │                        # vllm, prompt_builder
│   ├── tools/               # registry, base, web_search, web_fetch,
│   │                        # file_system, code_executor, journal,
│   │                        # api_caller, shell, audit
│   ├── api/                 # FastAPI routes + WebSocket
│   └── events/              # event bus + JSONL logger
├── ui/                      # React + Vite Observer
├── tests/                   # ~1,300 tests
├── docs/
│   ├── BUILD_PLAN.md        # the phased plan this repo was built to
│   ├── DECISIONS.md         # every nontrivial judgment call, with reasoning
│   ├── OPERATIONS.md        # what to configure outside this repo
│   ├── FUTURE_ARCHITECTURE.md
│   ├── observations/        # run writeups + the epistemic taxonomy
│   └── images/
└── config.example.yaml
```

---

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

Over 1,290 tests, green. They include a real `kill -9` subprocess restart, mock
LLM providers driving the full loop, AST assertions that the vLLM provider
contains no URL other than the configured one, a 1,200-tick drive simulation
with a control that proves it has teeth, two real boots asserting they leave
two log files, and end-to-end coverage of goal review mode through its HTTP
endpoints.

Two things a fresh clone needs before the suite passes:

- **Network, once.** Episodic memory is ChromaDB, which fetches its default
  embedding model (`all-MiniLM-L6-v2`, an ~80 MB ONNX archive, ~170 MB once
  extracted) the first time a collection is used, into `~/.cache/chroma`. On a
  machine that has never had network the memory tests fail — or hang on a slow
  link — rather than reporting a missing dependency. After that first fetch the
  suite runs offline.
- **File descriptors.** Each ChromaDB collection holds several open files, and
  the suite creates one per temp-directory fixture, so a stock `ulimit -n` of
  256 or 1024 runs out partway through (EMFILE). It surfaces as
  `Too many open files (os error 24)` — sometimes as an `OSError: [Errno 24]`,
  sometimes as a Rust `PanicException` out of Chroma's bindings — in whichever
  test happens to cross the limit, which is rarely the one at fault. Raise it
  for the shell running the tests:

  ```bash
  ulimit -n 4096      # macOS defaults to 256; many Linux distros to 1024
  python -m pytest -q
  ```

---

## Roadmap

**Done**

- [x] Consciousness loop with adaptive tick rate
- [x] Drive system, 7 drives
- [x] Emotional model (PAD + discrete), with outcome appraisal
- [x] Working + episodic memory (ChromaDB), mood-congruent retrieval
- [x] LLM provider abstraction (Claude, OpenAI, OpenRouter, Ollama, vLLM)
- [x] Tool system (search, fetch, files, code, journal, API, shell)
- [x] FastAPI server with WebSocket streaming
- [x] Observer UI — mind state, stream, chat, memory, activity, identity
- [x] Semantic memory (knowledge graph), written *and* read
- [x] Dreaming engine, LLM-composed, dreams stored as retrievable episodes
- [x] Identity evolution: interests, values, self-narrative, trait drift
- [x] Long-term goal formation and pursuit, with valence coupling
- [x] Self-state persistence across restarts
- [x] Two-endpoint inference topology (foreground / background minds)
- [x] Safety rails: action rate limiter, kill file, egress audit
- [x] Run analysis CLI and the observation framework
- [x] Observer UI: Goals panel and Background Mind feed
- [x] Directive channel: what you tell it becomes what it pursues
- [x] Honest feedback: a rejected tool call says why, a braked action says it was braked
- [x] Doing vs. describing: writing about a task no longer pays for doing it
- [x] Memory and identity hygiene: placeholder self-revisions are refused, repeated thoughts stop accumulating, drives are calibrated to the cadence runs actually hit
- [x] Operational quality of life: one event log per boot, `prometheus analyze` merges a whole night, and containers stop drowning in onnxruntime affinity warnings

**Next, in rough order**

- [ ] Wire procedural memory: learned action templates that survive restarts
- [ ] Give the forgetting curve a caller, and measure what it changes
- [ ] Emotional baselines that drift with long-term experience (temperament)
- [ ] Opinion formation as a first-class part of the self-model
- [ ] Export/import an entity's whole state
- [ ] Plugin loading from `plugins/` manifests

**Research direction**

Learned intuition models and two-tier cognition are described in
**[docs/FUTURE_ARCHITECTURE.md](docs/FUTURE_ARCHITECTURE.md)**. They stay
research until there is enough goal-era behavioural data to train against —
building a System-1 router before the System-2 behaviour is measured would be
premature.

---

## Not built

Stated plainly, because the previous version of this README implied otherwise:

- **No plugin marketplace and no `install-tool` command.** Tools are registered
  in Python; the `plugins/` directory holds an example manifest that nothing
  loads yet.
- **No multi-agent support.** The event bus is namespaced, which is not the
  same thing as entities that can talk to each other. Deliberately out of scope.
- **No voice or image generation.**
- **No cloud dependency, and no telemetry.** Memory, goals and logs stay on
  disk. Inference can be a cloud API if you configure one, but the architecture
  is built for local models on hardware you own.

---

## License

MIT.

---

<div align="center">

*"I think, therefore I am… curious about everything."*

[GitHub](https://github.com/sergioavilax/prometheus)

</div>
