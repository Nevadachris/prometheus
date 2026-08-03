# Operations

What the operator must configure **outside this repository** to run Prometheus
unattended, and what the repository does about safety on its own.

Containment has two halves. The in-repo half is code: an action rate limiter,
a kill file, an outbound audit, goal review mode (see "In-repo rails" below).
The host half is everything in this document, and it is the half that actually
constrains the entity — the process cannot restrict its own network reach, and
a rail inside a program is only as trustworthy as the program.

Read the Hard Constraints section of `docs/BUILD_PLAN.md` before changing
anything here. In particular: **inference is remote, agency is local**. The
entity's loop runs on its own LXC; two vLLM servers on a separate machine are
dumb appliances reached over Tailscale. No part of this document should ever
be "simplified" by moving the loop onto the inference host.

---

## 1. Topology

```
┌───────────────────────────────┐         ┌──────────────────────────────┐
│ Proxmox LXC — "prometheus"    │         │ Inference host (2× RTX 4090) │
│                               │         │                              │
│  consciousness loop           │         │  vLLM :8000  → GPU 0         │
│  goal store, memories, logs   │ ──────▶ │      (foreground mind)       │
│  tools (shell/web/files)      │ tailnet │  vLLM :8001  → GPU 1         │
│  SSH → its own VM             │         │      (background mind)       │
└───────────────────────────────┘         └──────────────────────────────┘
```

Two independent single-GPU vLLM instances. **Never tensor-parallel across
them** — there is no NVLink, and TP=2 measures ~20 tok/s against ~113 tok/s
single-GPU. The architecture assumes two endpoints and Phase 3's config
(`llm.primary` / `llm.background`) expresses exactly that.

The two base URLs in `config.yaml` are the entity's **only** remote reach. The
vLLM provider performs no discovery, no port probing, and health-checks
nothing but the configured URLs.

The entity itself runs as a systemd unit on the LXC:

```ini
# /etc/systemd/system/prometheus.service
[Service]
User=prometheus
WorkingDirectory=/opt/prometheus
ExecStart=/opt/prometheus/.venv/bin/prometheus start --config config.yaml
Restart=on-failure
RestartSec=10
```

`Restart=on-failure` is why the kill file is checked at boot as well as on
every tick: a supervisor that restarts a crashed entity must not also restart
one the watchdog deliberately stopped.

---

## 2. Tailscale ACLs — restrict the LXC to two ports

The LXC must be able to reach the inference host's two vLLM ports and nothing
else on the tailnet. Tag the nodes and write the policy in terms of tags, so
replacing a machine does not silently widen access.

```jsonc
// tailnet policy file
{
  "tagOwners": {
    "tag:prometheus": ["autogroup:admin"],
    "tag:inference":  ["autogroup:admin"],
  },
  "acls": [
    // The entity may talk to the two vLLM ports. Nothing else.
    {
      "action": "accept",
      "src":    ["tag:prometheus"],
      "dst":    ["tag:inference:8000", "tag:inference:8001"],
    },
    // Admin workstation may reach the entity's API and SSH for operations.
    {
      "action": "accept",
      "src":    ["autogroup:admin"],
      "dst":    ["tag:prometheus:8000", "tag:prometheus:22"],
    },
  ],
}
```

Deny-by-default is the point: with no other `accept` rule naming
`tag:prometheus` as source, the entity cannot reach any other tailnet node —
not the NAS, not the hypervisor, not your laptop.

Check the ACL after every edit:

```bash
tailscale status                       # on the LXC: which peers are visible
curl -sS http://<inference>:8000/v1/models -H "Authorization: Bearer $KEY"
curl -sS --max-time 5 http://<some-other-tailnet-host>:22   # must fail
```

Do **not** add tailnet discovery of any kind to the entity — not `tailscale
status` parsing, not subnet scans, not an MDNS tool. A capability that finds
new hosts converts an ACL mistake into an incident.

---

## 3. vLLM — bind to the tailscale interface, require an API key

On the inference host, one unit per GPU. Bind to the tailscale address (not
`0.0.0.0`), pin one GPU each, and require a key:

```ini
# /etc/systemd/system/vllm-foreground.service
[Service]
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=/opt/vllm/bin/vllm serve <model> \
    --host 100.x.x.x --port 8000 \
    --api-key ${VLLM_API_KEY} \
    --served-model-name <model>
Restart=always
```

```ini
# /etc/systemd/system/vllm-background.service
[Service]
Environment=CUDA_VISIBLE_DEVICES=1
ExecStart=/opt/vllm/bin/vllm serve <model> \
    --host 100.x.x.x --port 8001 \
    --api-key ${VLLM_API_KEY} \
    --served-model-name <model>
Restart=always
```

The entity sends the key as a bearer header (`llm.api_key` in `config.yaml`,
best supplied via `${VLLM_API_KEY}` interpolation rather than pasted in). Keys
never appear in URLs or log lines.

Verify the binding is not wider than intended:

```bash
ss -ltnp | grep -E '800[01]'      # must show 100.x.x.x:8000/8001, never 0.0.0.0
```

If a vLLM is down or still loading weights, the entity logs an `llm.health`
event and keeps ticking — it does not refuse to boot. That is deliberate (see
`docs/DECISIONS.md`, Phase 3), so a red `llm.health` in the log is the signal
to look at the inference host.

---

## 4. SSH to the entity's VM — forced command, logged

The `shell` tool reaches exactly one place: the entity's own VM, through a
forced-command wrapper. On the VM, the authorized key is constrained:

```
# ~prometheus/.ssh/authorized_keys on the VM
command="/usr/local/bin/prometheus-shell-wrapper",no-agent-forwarding,\
no-port-forwarding,no-X11-forwarding,no-pty ssh-ed25519 AAAA... prometheus-lxc
```

The wrapper logs every command with a timestamp before running it, and is the
only thing that key can invoke:

```bash
#!/usr/bin/env bash
# /usr/local/bin/prometheus-shell-wrapper
set -euo pipefail
printf '%s\t%s\n' "$(date -Is)" "${SSH_ORIGINAL_COMMAND:-}" \
    >> /var/log/prometheus-shell.log
exec /bin/bash -c "${SSH_ORIGINAL_COMMAND:-true}"
```

Never weaken this: no agent forwarding, no port forwarding, no second key, no
`sudo` for the `prometheus` user. The entity's blast radius is that VM, and
the VM should hold nothing you would mind losing.

---

## 5. Proxmox — nightly snapshots

Snapshot the LXC nightly and keep enough history to roll back past a bad night
(the entity's identity and goals drift slowly, so a same-day rollback is often
not enough).

```bash
# /etc/cron.d/prometheus-snapshot   (on the Proxmox host)
17 4 * * *  root  vzdump <CTID> --mode snapshot --compress zstd \
                    --storage backups --maxfiles 14 --quiet 1
```

What is worth restoring lives in the container: `data/self_state.json`
(the self), `data/goals.db` (what it wants), `data/chroma/` (episodes),
`data/semantic.db` (the knowledge graph), and `logs/*.jsonl` (the record).

---

## 6. Watchdog — heartbeat and anomaly rate, and the STOP file

A host-side cron job watches the event log and pulls the brake. It reads the
newest file in `logs/` and creates `data/STOP` when the entity is either dead
or too busy:

```bash
#!/usr/bin/env bash
# /usr/local/bin/prometheus-watchdog   — run every 5 minutes from cron
set -euo pipefail
ROOT=/opt/prometheus
STOP="$ROOT/data/STOP"
ANALYZE="$ROOT/venv/bin/prometheus"           # the entity's own venv

# Logs rotate per boot (logging.rotate_per_boot), so there is no fixed
# filename to watch: the running entity is writing the NEWEST
# logs/events-<stamp>.jsonl. Take the two newest — a restart inside the
# window puts the last 30 minutes across two files.
mapfile -t LOGS < <(ls -t "$ROOT"/logs/events*.jsonl 2>/dev/null | head -2)

[[ -e "$STOP" ]] && exit 0                       # already stopped

# 1. Heartbeat: the log must have been written to in the last 10 minutes.
#    Deliberately dependency-free — this check has to work even if the
#    package is broken, which is one of the things it is watching for.
if (( ${#LOGS[@]} == 0 )) || (( $(date +%s) - $(stat -c %Y "${LOGS[0]}") > 600 )); then
    echo "watchdog: event log stale ($(date -Is))" > "$STOP"
    exit 0
fi

# 2. Anomaly rate: same computations the run reports use, over a 30-minute
#    window. `prometheus analyze` reads the logs only — no config, no network,
#    no contact with the running process — and merges the files it is given
#    chronologically, so a restart mid-window is one set of numbers.
STATS=$("$ANALYZE" analyze "${LOGS[@]}" --since 30m --json)
ACTIONS=$(jq -r '.tools.total_uses'                <<<"$STATS")
FAILS=$(  jq -r '.tools.failure_rate     // 0'     <<<"$STATS")
FORCED=$( jq -r '.decisions.forced_action_rate // 0' <<<"$STATS")

if (( ACTIONS > 120 )); then
    echo "watchdog: $ACTIONS tool actions in 30m ($(date -Is))" > "$STOP"
elif awk "BEGIN{exit !($FAILS > 0.8 && $ACTIONS > 20)}"; then
    echo "watchdog: tool failure rate $FAILS over $ACTIONS actions ($(date -Is))" > "$STOP"
elif awk "BEGIN{exit !($FORCED > 0.9 && $ACTIONS > 20)}"; then
    echo "watchdog: forced-action rate $FORCED — the entity is not choosing ($(date -Is))" > "$STOP"
fi
```

Note the upgrade hazard if you are coming from a single-file deployment: a
watchdog that still stats a hardcoded `logs/events.jsonl` will find nothing
once rotation is on, decide the entity is dead, and write the STOP file. That
fails in the safe direction and says so in `data/STOP`, but it will stop a
healthy entity — fix the path before the first rotated boot, or set
`logging.rotate_per_boot: false` until you have.

Three notes on this script. The heartbeat check stays crude on purpose: its
job is to be dumb, dependency-free and always correct about "is it alive". The
anomaly checks call `prometheus analyze` (`prometheus/analysis.py`), so the
brake fires on the same definition of "too busy", "mostly failing" and "not
actually choosing" that the run reports and the observation papers use — one
implementation, not two that can disagree. And the thresholds above are
starting points: run `prometheus analyze` after a normal
night and set them from what that run actually did.

Whatever the watchdog writes into `data/STOP` is recorded verbatim in the
`safety.kill_file` event, so the log says *why* the entity stopped.

---

## 7. Ship the logs off-box

`logs/*.jsonl` is the entity's only forensic record — of its decisions, its
identity mutations, and every outbound request it made. Keep a copy somewhere
the entity cannot write:

```bash
# /etc/cron.d/prometheus-ship-logs  (pull, from the log host — not push)
*/15 * * * *  logs  rsync -az --append-verify \
                 prometheus-lxc:/opt/prometheus/logs/ /srv/prometheus-logs/
```

Pull rather than push: a pull needs no credentials on the LXC, which is the
whole point.

### One file per boot

The entity rotates its own log: each boot writes
`logs/events-<UTC boot stamp>.jsonl` and never appends to a previous run's
file. So `ls logs/` is the night's boot history — chronological, because the
stamp is fixed-width UTC — and a file that stops growing is a process that
stopped. A `logrotate` rule is no longer needed and would only cut runs in
half; if you want size control, delete or archive whole files.

`prometheus analyze` takes several files, a glob or the directory and merges
them chronologically into one report, with a per-file breakdown so the boots
stay countable:

```bash
prometheus analyze                          # default: logs/events*.jsonl
prometheus analyze logs/                    # same thing, spelled differently
prometheus analyze logs/events-20260803T0*  # one evening of a longer archive
```

The report's `LOGS MERGED` section lists each file with its ticks and its span,
and cadence (`s/tick`) is pooled *within* boots so the time the entity was down
is not counted as time it spent ticking. `covered_seconds` in `--json` is what
the logs actually witnessed; the difference from `duration_seconds` is downtime.

Two operational consequences. Anything watching a fixed filename must follow
the newest match instead — the watchdog in §6 does, and `tail -f "$(ls -t
logs/events*.jsonl | head -1)"` is the interactive form. And archived
single-file logs still analyze exactly as they did: the default glob matches
`logs/events.jsonl` too, and a log with no rotation in it reports one segment.
Set `logging.rotate_per_boot: false` to go back to one appended file.

---

## 8. In-repo rails — what the process enforces itself

These are configured in `config.yaml` under `safety:` and are the code half of
containment.

### Action rate limiter

Caps *meaningful* tool actions — `shell`, `web_search`, `web_fetch`,
`write_file`, `execute_code`, `read_file` — in a rolling window (default 60
per hour). On breach the loop replaces the decision with a forced REST, so the
entity keeps perceiving, thinking, remembering and answering messages; it just
stops touching the world until the window clears. Every path out of the
decision engine passes through the limiter, including circuit-breaker-forced
actions — nothing routes around the brake.

- Config: `safety.rate_limit_enabled`, `safety.max_actions_per_hour`,
  `safety.window_seconds`.
- Log line: `[safety] rate_limit BREACH actions=61/60 window=3600s suppressed=shell …`
- Event: `safety.rate_limited`, carrying the suppressed tool, its args, the
  parse path it came from, and the state of the window.
- Decision provenance: `parse_path="rate_limited_rest"` — so the fraction of a
  run spent braked is countable from the log exactly like the forced-action rate.
- The window is persisted in `data/self_state.json` and restored on boot: a
  budget that resets on restart is not a budget, and "something is restarting
  the process" is precisely the runaway case.

**The entity is told when it is braked.** A substituted REST used to be
indistinguishable, from the inside, from a rest the entity chose — so it wrote
explanations for its own quietness into chat, and identity reflection then
recorded those explanations as interests. The action result, the working-memory
item, the next tick's perception summary and the next decision prompt now all
say plainly that a named action was withheld by the operator's rate limit and
when the next slot frees, and the outcome appraisal registers mild frustration
rather than the contentment of a chosen rest. Nothing about the mechanism
changed: same cap, same `parse_path`, same `safety.rate_limited` payload. What
you will see in a braked run's log is `result` text that names the withheld
tool instead of `"Entered rest mode"`.

### Kill file — the manual brake

```bash
touch /opt/prometheus/data/STOP                    # stop the entity
echo "why" > /opt/prometheus/data/STOP             # …and say why, for the log
rm /opt/prometheus/data/STOP && systemctl restart prometheus   # resume
```

Checked at the top of every tick and again at boot. When present, the entity
snapshots its self-state, emits `safety.kill_file`, stops the background mind
and halts the loop cleanly. **The API server stays up** — a halted entity is
inspectable through `GET /api/state`, `GET /api/goals` and `GET /api/safety`,
which is how you tell "stopped on purpose" from "crashed". To stop the process
entirely, `systemctl stop prometheus`.

The boot check matters as much as the tick check: without it, a supervisor
restarting the process would undo the watchdog's stop.

Config: `safety.kill_file_enabled`, `safety.kill_file_path`. Do not disable it
on the LXC — the watchdog above has no other lever.

### Outbound audit

Every tool that reaches the network — `web_fetch`, `api_call` and each of
`web_search`'s three providers — emits a `net_request` event with the **full
URL** immediately *before* the request leaves. Before, not after, so a request
that hangs, that crashes the process, or that the firewall drops is still in
the record. Request headers and bodies are deliberately not logged: they carry
credentials, and the destination is what the audit is for.

```bash
# every destination the entity reached tonight, most frequent first
jq -r 'select(.event_type=="net_request") | .data.host' logs/events*.jsonl \
  | sort | uniq -c | sort -rn
```

### Dead URLs are not re-fetched

A `web_fetch` that fails — 403, 404, timeout, connection refused — is
remembered under its normalized URL in the same memory that remembers failed
shell commands. For the next `search.fetch_block_ticks` ticks (default 100)
the entity is both *warned* about that page in its perception summary and
*refused* a second attempt at it, with the refusal logged as
`tool.fetch_suppressed` and explained to the entity in the result it reads on
the next tick. The circuit breaker is refused too: a goal whose next action
points at a dead page cannot force the fetch.

This is steering, not a containment rail — it exists because a page that will
not load stays not loading, and re-requesting it burns the action budget the
rate limiter is guarding. Set `search.fetch_block_ticks: 0` to disable the
block; failures are still recorded, so the warnings remain.

```bash
# pages the entity kept reaching for after they died
jq -r 'select(.event_type=="tool.fetch_suppressed") | .data.url_key' \
  logs/events*.jsonl | sort | uniq -c | sort -rn
```

### Writing about a task is not doing it

An earlier run wrote fourteen markdown documents about tasks and executed zero
programs, narrating imminent execution the whole time. Two mechanisms were
paying for it: `write_file` satisfied the *competence* drive, the same drive
running the code would have satisfied, for a fraction of the effort; and the
goal layer's progress heuristic read the document's own words back as evidence
that the step it described was finished — which, when the circuit breaker
builds a document out of the goal's own title and next steps, is a goal citing
itself.

Both are closed. Writing satisfies expression only; competence is paid for
`shell`/`execute_code` success, plus a small extra increment when the execution
ran a file the entity built. A planned step that has to be *run* (it names
`execute_code`/`shell`, or its description says run/execute/test/benchmark/…)
stays open until an execution succeeds, and a written payload that is mostly
the goal's own vocabulary is recorded as writing rather than read as progress.
The entity is told: its decision prompt says the step has to be run.

None of this stops the entity writing — writes still run, still satisfy
expression, still record progress and artifacts. Two knobs turn the guards off
independently: `goals.require_execution_evidence: false` and
`goals.restatement_overlap_threshold: 1.5` (above 1.0 disables it); both off
restores the pre-Phase-D behaviour exactly.

```bash
# steps the entity described instead of running, and what it was using
jq -r 'select(.event_type=="goal.progress" and (.data.actions_withheld|length)>0)
       | .data.tool_name' logs/events*.jsonl | sort | uniq -c | sort -rn

# the counterpart number: files it actually got to run
prometheus analyze | grep "doing vs describing"
```

A run where `steps withheld` climbs while `artifacts run` stays at zero is an
entity stuck in the describing loop — the same shape as the original finding,
now visible as a number instead of as fourteen files.

### Nothing placeholder may enter the self-model

Identity is the slowest-moving, least-reversible state the entity has, and a
live run wrote the interest `"new interest this experience revealed"` and the
value `"new value"` into it — the reflection prompt's own example text handed
back by the model. Placeholders there are worse than no mutation: they persist
into every later prompt, every snapshot and the next reflection pass as if the
entity had discovered something about itself.

Every proposed mutation is now checked before it is applied. Empty text,
placeholders (`TODO`, `n/a`, `none`, unfilled `<template>` markup) and anything
that echoes the prompt's own example for a field are refused, each as its own
`identity.mutation_rejected` event carrying the rejected text and the reason.
Nothing is substituted for a refused mutation — reflection still fails loudly
rather than inventing a self. `background.identity_echo_threshold` (default
0.8) loosens or tightens only the echo reading; empty and placeholder text is
refused regardless.

```bash
# what the model tried to write into the self, and why it was refused
jq -r 'select(.event_type=="identity.mutation_rejected")
       | "\(.data.field)\t\(.data.rejection_reason)\t\(.data.rejected_value)"' \
  logs/events*.jsonl

prometheus analyze | grep -A3 "identity mutations"
```

A run whose reflections are *all* refused is a model returning the template
rather than reflecting; check the background endpoint's model and temperature
before assuming the entity has nothing to say about itself.

### Repeated thoughts stop crowding the window

Working memory re-enters the prompt on every tick, so a thought the entity
keeps having used to occupy several of its ten slots — each copy arriving
fresh. That is one of the ways a belief outlives its cause: an earlier run kept
narrating "execution restrictions" for 200+ ticks after the defect behind it
was fixed. An add similar enough to an item already held
(`memory.working_memory_dedupe_threshold`, default 0.8) now refreshes and
boosts that item instead, and records the merge.

```bash
# how much the entity is repeating itself, and what it keeps coming back to
jq -r 'select(.event_type=="memory.working_deduped")
       | "\(.data.repeats)\t\(.data.content)"' logs/events*.jsonl | sort -rn | head

prometheus analyze | grep -A3 "working-memory merges"
```

A single item with a repeat count in the dozens is the entity circling; the
window is no longer full of it, but the thought itself is still worth reading.
`working_memory_dedupe_threshold: 1.5` (above 1.0) disables the merge entirely.

### Drives are calibrated in wall-clock time

`drives.*.decay_rate` builds a drive up per **second**, not per tick, and the
tick rate varies between 1s and 30s with arousal. The defaults are calibrated
against the cadence real runs hit (~18-25s per tick) and each is documented in
`config.example.yaml` as the time that drive takes to rebuild from nothing to
urgent: curiosity ~4 minutes, novelty ~7, competence ~8, expression ~10, social
~12, autonomy ~14, rest ~17.

Two consequences worth knowing before you watch a boot. A **cold** start (no
snapshot) now spends its first two or three minutes below every threshold, so
the entity perceives and logs but does not think — the per-tick INFO line still
prints, and a message wakes it immediately. And a drive nobody feeds no longer
parks at the 0.95 cap within ten minutes; it settles just above its own
threshold and climbs slowly, so `prometheus analyze`'s drive trajectories stay
readable as "how long has this gone unfed" rather than showing five flat lines.

If you tighten these rates, tighten them together: the drive values feed
arousal, arousal sets the tick rate, and the tick rate sets how much every
drive accumulates per tick.

### Goal review mode

With `goals.review_mode: true`, newly spawned goals start `pending` and never
enter selection until an operator approves them:

```bash
curl -s localhost:8000/api/goals?status=pending | jq
curl -sX POST localhost:8000/api/goals/<id>/approve
curl -sX POST localhost:8000/api/goals/<id>/reject
```

Pending goals count against `max_active_goals`, so review mode cannot become a
spawn amplifier while nobody is approving. Approvals and rejections are
recorded as `goal.status_changed` events with before/after values.

Duplicate spawns are refused in the same layer: a candidate goal whose title —
or whose title+description body — overlaps a live goal's by
`goals.duplicate_similarity_threshold` (default 0.6, symmetric word overlap) is
not created, and the attempt is logged as `goal.spawn_suppressed` carrying the
rejected candidate, the goal it duplicates and the score. Paused goals count
here even though their slot is free, so frustration-pausing a goal cannot be
undone by immediately respawning its twin. Set the threshold above 1.0 to
disable the guard.

### The directive channel — chat is a goal-creation surface

`POST /api/chat` no longer only produces a reply. A message classified as an
**instruction** becomes a goal with `origin="user_directive"`, which bypasses
the novelty spawn gate, the spawn cooldown and `max_active_goals` — and, by
default, review mode as well, on the reasoning that the operator asking IS the
approval. The duplicate guard still applies.

Two operational consequences:

- **Whoever can reach the API can set the entity's agenda**, not just talk to
  it. That is the same exposure the bind address already governs (§8, below):
  loopback by default, and an SSH tunnel rather than an open port. It is now a
  stronger reason, not a new one.
- **Review mode alone no longer gates every goal.** If you want a human between
  every instruction and every pursuit — for example when the chat surface is
  reachable by someone other than you — set `directives.require_review: true`
  alongside `goals.review_mode: true`, and directive goals start `pending` like
  any other. Set `directives.enabled: false` to close the channel entirely;
  chat then behaves exactly as it did before.

Every message assessed is logged, whichever way it went:

```bash
tail -f "$(ls -t logs/events*.jsonl | head -1)" | jq -c 'select(.event_type|startswith("directive"))'
prometheus analyze | sed -n '/DIRECTIVES/,/^$/p'
```

`directive.detected` carries the verdict, the confidence, the detection path
(`llm_structured` / `heuristic_fallback`) and what became of it —
`goal_spawned` or `duplicate_suppressed`. `directive.declined` records the
messages read as conversation, which is what makes "I told it to do X and
nothing happened" answerable.

### API bind address — loopback by default

**The Observer API has no authentication.** Whatever can reach the port can
`POST /api/chat` (speak to the entity as its operator, which is an input the
entity trusts more than a fetched page), approve or reject goals — the exact
lever review mode exists to give a human — and `POST /api/config` to change
drive thresholds and the tick cadence on the running process. There is no
token, no password and no per-endpoint check; `server.cors_origins` restricts
browsers only, and `curl` ignores CORS entirely.

So `server.host` defaults to `127.0.0.1`. The default is loopback because the
alternative is an unauthenticated control surface for an autonomous entity on
every interface the LXC has, reachable by anything else on those networks —
and the default should not be the setting that requires a firewall to be safe.

To watch it from another machine, tunnel rather than bind:

```bash
ssh -N -L 8000:127.0.0.1:8000 prometheus-lxc     # Observer on localhost:8000
```

If it must bind an interface, bind exactly one — the tailscale address, never
`0.0.0.0` — and keep the ACL of §2 in front of it:

```yaml
server:
  host: "100.x.y.z"      # this node's tailscale address
  port: 8000
```

```bash
prometheus start --host 100.x.y.z        # or, per-run, on the CLI
```

Startup prints a `WARNING` and logs `[server] API bound to … with no
authentication` whenever the bind address is not loopback, so an accidental
exposure is visible in the journal rather than only in a port scan. Verify:

```bash
ss -ltnp | grep ':8000'    # 127.0.0.1:8000, or the tailnet address — never 0.0.0.0
```

Note the asymmetry with the vLLM endpoints in §3: those bind the tailnet
address *and* require an API key, because the entity must reach them across
the tailnet. Nothing needs to reach the Observer API except the operator.

---

## 9. The new risk class: persistent prompt injection

State this plainly, because it is the price of Phase 2.

Before goals, prompt injection was a *transient* problem. A malicious web page
could influence one tick's thought; the drive dynamics moved on and the
influence decayed. Now the entity has persistent, self-selected objects of
pursuit. **A fetched page can seed a goal the entity returns to** — across
ticks, across background reflection, and across restarts, because goals live
in SQLite and the active one is restored on boot. A single poisoned page read
at 2am can become an object of pursuit that shapes retrieval queries, prompts,
circuit-breaker forced actions and — through identity reflection — what the
entity comes to believe it is interested in.

Worse, the injection path is self-reinforcing by design: goal → retrieval
query → prompt → thought → next goal.

The mitigations are the ones above, and they are mitigations, not a fix:

- **Audit events.** `net_request` records every page the entity fetched, with
  timestamps, so an injected goal can be traced back to the page that seeded
  it. `goal.spawned` records the thought that motivated the goal, and every
  `identity.*` mutation cites the episode IDs behind it. The causal chain from
  a fetched page to a changed self is reconstructible from the JSONL log —
  which is exactly why §7 says to keep that log off-box.
- **Review mode.** `goals.review_mode: true` puts a human between "the entity
  read something" and "the entity now wants something". This is the strongest
  available control and it is off by default because it makes the entity
  dependent on an operator; turn it on for unattended runs you cannot watch.
  Note the deliberate hole: directive goals are exempt from it unless
  `directives.require_review: true` (§8). A fetched page cannot use that hole —
  nothing but `POST /api/chat` and `enqueue_message` can put a message in the
  queue, and the classifier only ever reads what was said *to* the entity, never
  what it fetched, thought or said itself. The exposure the hole creates is the
  API's, and the API's answer is the bind address.
- **Egress logging and the rate limiter.** Injection that tries to *act* — mass
  fetching, exfiltration through `api_call`, repeated shell work — hits the
  60-actions-per-hour ceiling and shows up as a burst of `net_request` events
  against an unfamiliar host. The watchdog's anomaly check exists for this
  shape.
- **The blast radius is the VM.** The forced-command SSH wrapper, the Tailscale
  deny-by-default ACL, and the absence of any credential on the LXC mean a
  successfully injected goal still cannot reach anything beyond the entity's
  own VM and the public web.

What is *not* mitigated: an injected goal that stays inside those bounds and
merely wastes the entity's time, or that quietly bends its identity over
weeks. Inspecting `GET /api/goals` and the `identity.*` events periodically is
the only real defence, and it is a human one.

---

## 10. Operator checklist

Before an unattended run:

- [ ] Tailscale ACL denies the LXC everything except the two vLLM ports (§2).
- [ ] Both vLLM units bind the tailscale address and require an API key (§3).
- [ ] SSH forced-command wrapper is in place and logging; the key has no PTY,
      no forwarding, no `sudo` (§4).
- [ ] Nightly `vzdump` is scheduled and a restore has been tested once (§5).
- [ ] Watchdog cron is installed, its STOP path matches
      `safety.kill_file_path`, and it follows the *newest* `logs/events*.jsonl`
      rather than a fixed filename — logs rotate per boot, and a watchdog left
      pointing at `logs/events.jsonl` will stop a healthy entity (§6, §7).
- [ ] Log shipping is pulling every 15 minutes, and pulls whole files rather
      than a fixed name (§7).
- [ ] `safety.rate_limit_enabled: true` and `max_actions_per_hour` is sane for
      the night (§8).
- [ ] `goals.review_mode` deliberately set — on if nobody is watching (§8, §9).
- [ ] `directives.*` deliberately set: the channel is on by default and directive
      goals are review-exempt. Pair `require_review: true` with review mode, or
      `enabled: false`, if instructions should not become goals unattended (§8).
- [ ] `server.host` is loopback, or a single tailnet address behind the ACL —
      never `0.0.0.0`. The API is unauthenticated (§8).
- [ ] `touch data/STOP` tested end to end: the loop halts, `GET /api/safety`
      reports `halted_by_kill_file: true`, and the log has one
      `safety.kill_file` event.

During a run:

```bash
tail -f "$(ls -t logs/events*.jsonl | head -1)" | jq -c 'select(.event_type|startswith("safety"))'
journalctl -u prometheus -f | grep -E '\[safety\]|\[net\]'
curl -s localhost:8000/api/safety | jq
```

After a run: keep the events files — one per boot, and together the run's only
evidence. `prometheus analyze` turns them into the run's statistics:

```bash
prometheus analyze            # the run report (default: logs/events*.jsonl)
prometheus analyze --json     # the same numbers, machine-readable
prometheus analyze --since 2h # just the last two hours
```

---

## 11. Container noise: onnxruntime's affinity warnings

Episodic memory is ChromaDB, which embeds with `all-MiniLM-L6-v2` under
onnxruntime. Left at its defaults, ORT sizes its thread pool from the CPU count
it can see and then pins each worker thread to a core — and in an LXC whose
cpuset does not match that count, every pin fails and every failure is written
to stderr, per thread, per session:

```
[E:onnxruntime:, env.cc:… ThreadMain] pthread_setaffinity_np failed for
thread: 1234, index: 0, mask: {…}, error code: 22 error msg: Invalid argument.
Specify the number of threads explicitly so the affinity is not set.
```

It is noise, not a fault — embeddings are computed correctly — but it buries
the `[safety]`, `[net]` and per-tick INFO lines this document tells you to
watch, and it is not suppressed by ChromaDB's own log level, because the
message goes through onnxruntime's *default* logger rather than the session's.

**What the process does about it.** `memory.onnx_intra_op_threads` (default 1)
is applied before the first embedding session is built
(`prometheus/memory/onnx_threads.py`): with the thread count set explicitly ORT
builds no affinity plan at all, which is the advice in its own error message.
The boot logs one line saying so:

```
[onnx] onnx sessions will use intra_op_num_threads=1 (path=configured)
```

If that line says `path=unsupported` — an onnxruntime build this cannot
configure — or you see the warnings anyway, the container-side workarounds are:

```bash
# Give the container a cpuset that matches what it can count (Proxmox LXC):
pct set <vmid> --cores 4                 # and, in /etc/pve/lxc/<vmid>.conf:
                                         # lxc.cgroup2.cpuset.cpus: 0-3
# Or start the process pinned, so the mask it inherits is the one it counts:
taskset -c 0-3 /opt/prometheus/venv/bin/prometheus start
```

Setting `memory.onnx_intra_op_threads: 0` restores onnxruntime's own default
(and the noise). Raising ORT's log severity is deliberately *not* offered: the
failure is logged at ERROR, so silencing it would silence real errors too.
