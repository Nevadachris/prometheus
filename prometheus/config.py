"""Configuration management with YAML loading and environment variable interpolation."""

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


def _interpolate_env_vars(value: Any) -> Any:
    """Recursively interpolate ${ENV_VAR} patterns in config values.

    If an env var is not set, replaces with empty string rather than raising,
    allowing optional config values like API keys to be left unset.
    """
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")
        def replacer(match: re.Match) -> str:
            env_var = match.group(1)
            return os.environ.get(env_var, "")
        return pattern.sub(replacer, value)
    elif isinstance(value, dict):
        return {k: _interpolate_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_interpolate_env_vars(item) for item in value]
    return value


class LLMConfig(BaseModel):
    """LLM provider configuration.

    This model is both the *endpoint* shape (provider, model, credentials,
    generation params) and the container for the two endpoints the architecture
    uses: `primary` (foreground mind — thoughts, decisions, chat) and
    `background` (background mind — dreams, consolidation, identity
    reflection). Fields set at the top level are shared defaults; each nested
    block overrides only the fields it names. `background` falls back to
    `primary` entirely when unset.

    Resolve an endpoint with `resolve_primary()` / `resolve_background()` —
    never read `config.llm.base_url` directly when an endpoint is meant, or a
    config that sets URLs per endpoint will be silently ignored.
    """

    provider: str = "anthropic"
    model: str = "claude-opus-4-20250514"
    api_key: str = ""
    base_url: str | None = None
    temperature: float = 0.8
    max_tokens: int = 4096
    timeout: float = 30.0

    # Local-model (Ollama) robustness knobs. Ignored by cloud providers that
    # don't use them, so they're safe to leave set when switching providers.
    num_ctx: int | None = None
    """Context window size (Ollama `num_ctx`). Prevents silent prompt truncation
    of the large injected cognitive state. None lets the model's Modelfile default
    apply (often only 2k-4k)."""

    keep_alive: str | None = None
    """How long Ollama keeps the model resident between requests (e.g. "30m").
    Avoids cold-reloads between sparse ticks. None uses Ollama's default."""

    decision_temperature: float | None = None
    """Temperature override for the structured decision call only. A low value
    (e.g. 0.2) makes decision JSON more reliable. None falls back to `temperature`."""

    prewarm: bool = False
    """Issue a tiny generation at startup to load the model into VRAM, so the
    first real tick doesn't time out on a cold load."""

    extra_params: dict[str, Any] = Field(default_factory=dict)
    """Extra request-body fields merged into every request (vLLM sampler knobs
    the dedicated fields don't cover: top_p, top_k, repetition_penalty, min_p).
    `model`, `messages`, `temperature` and `max_tokens` always win over these."""

    role: str = "primary"
    """Which mind this endpoint serves — `primary` (foreground) or `background`.
    Set by `resolve_primary()` / `resolve_background()`; it labels log lines and
    events so two endpoints are distinguishable in an overnight run. Setting it
    by hand in YAML has no effect."""

    primary: "LLMConfig | None" = None
    """Foreground-mind endpoint. Overrides the top-level fields it names;
    everything it omits is inherited. Unset = the top-level block IS the
    primary endpoint (the single-endpoint config shape)."""

    background: "LLMConfig | None" = None
    """Background-mind endpoint (its own GPU, its own cadence). Unset = the
    background mind shares the primary endpoint."""

    @model_validator(mode="after")
    def _reject_nested_endpoints(self) -> "LLMConfig":
        """An endpoint block may not itself declare endpoints.

        `llm.primary.background` looks meaningful and is not; failing loudly at
        load time beats silently ignoring a URL the operator believed was live.
        """
        for name in ("primary", "background"):
            block = getattr(self, name)
            if block is not None and (block.primary is not None or block.background is not None):
                raise ValueError(
                    f"llm.{name} must not itself define primary/background blocks — "
                    f"endpoint blocks are leaves"
                )
        return self

    def _resolve(self, block: "LLMConfig | None", role: str) -> "LLMConfig":
        """Merge an endpoint block over the shared top-level defaults."""
        shared = self.model_dump(exclude={"primary", "background", "role"})
        if block is not None:
            # Only fields the block actually names override the shared defaults —
            # pydantic defaults must not masquerade as operator intent.
            shared.update({
                field: getattr(block, field)
                for field in block.model_fields_set
                if field not in {"primary", "background", "role"}
            })
        return LLMConfig(**shared, role=role)

    def resolve_primary(self) -> "LLMConfig":
        """The foreground mind's endpoint (thoughts, decisions, chat)."""
        return self._resolve(self.primary, "primary")

    def resolve_background(self) -> "LLMConfig":
        """The background mind's endpoint, falling back to the primary's."""
        return self._resolve(self.background if self.background is not None else self.primary,
                             "background")

    def has_distinct_background(self) -> bool:
        """Whether the background mind has its own endpoint block configured."""
        return self.background is not None


LLMConfig.model_rebuild()


class DriveConfig(BaseModel):
    """Configuration for a single drive."""

    initial_value: float = 0.0

    decay_rate: float = 0.01
    """How much the drive builds up per SECOND of wall clock, not per tick.
    The defaults below are calibrated against the cadence real runs actually
    hit (~18-25s between ticks); the rebuild time each one implies is stated
    with it."""

    threshold: float = 0.7
    satisfaction_rate: float = 0.3
    weight: float = 1.0


class DrivesConfig(BaseModel):
    """Configuration for all drives.

    The rates below are the Build Plan 2 Phase E retune (finding F7). The
    originals were about an order of magnitude faster and, at the cadence real
    runs measured, every drive reached its threshold within a minute or two of
    being satisfied and then climbed to the hard cap: three instrumented runs
    found five drives pinned at 0.95 for nearly their whole duration and
    curiosity dead from tick ~10 onward. Each rate is now expressed as a
    wall-clock rebuild time — how long, doing nothing about it, the entity
    takes to go from nothing to urgent — because the tick rate varies with
    arousal and a per-tick calibration silently changes shape when it does.

    This is a measured-mechanism change: runs before and after this commit are
    not comparable on drive values or anything derived from them. See
    docs/DECISIONS.md and docs/observations/README.md.
    """

    curiosity: DriveConfig = DriveConfig(
        # ~4 minutes from nothing to urgent: the entity should notice it has
        # not learned anything on the order of ten ticks, not two.
        initial_value=0.3, decay_rate=0.003, threshold=0.7,
        satisfaction_rate=0.3, weight=1.0,
    )
    social: DriveConfig = DriveConfig(
        # ~12 minutes. Nobody is obliged to be there, so wanting contact
        # should build slowly enough to survive a quiet stretch.
        initial_value=0.2, decay_rate=0.0008, threshold=0.6,
        satisfaction_rate=0.25, weight=0.9,
    )
    competence: DriveConfig = DriveConfig(
        # ~8 minutes. Paid only by work that RAN (Phase D), so it must not
        # rebuild faster than the entity can plausibly run something.
        initial_value=0.1, decay_rate=0.001, threshold=0.5,
        satisfaction_rate=0.2, weight=0.8,
    )
    autonomy: DriveConfig = DriveConfig(
        # ~14 minutes — the slowest of the appetites, and the one with the
        # fewest satisfying actions.
        initial_value=0.1, decay_rate=0.0007, threshold=0.6,
        satisfaction_rate=0.2, weight=0.7,
    )
    novelty: DriveConfig = DriveConfig(
        # ~7 minutes. Satisfied mostly by first-time and unrepeated actions,
        # which get scarcer as a session goes on.
        initial_value=0.4, decay_rate=0.0015, threshold=0.65,
        satisfaction_rate=0.35, weight=0.9,
    )
    rest: DriveConfig = DriveConfig(
        # ~17 minutes of activity before rest becomes urgent, and one rest is
        # a pause rather than a night's sleep: at the old 0.4 a single REST
        # emptied the drive completely, which is why rest oscillated between
        # saturated and satisfied-instantly instead of cycling.
        initial_value=0.0, decay_rate=0.0008, threshold=0.8,
        satisfaction_rate=0.15, weight=0.6,
    )
    expression: DriveConfig = DriveConfig(
        # ~10 minutes. Writing pays this and nothing else (Phase D).
        initial_value=0.2, decay_rate=0.001, threshold=0.6,
        satisfaction_rate=0.25, weight=0.8,
    )

    thinking_curiosity_fraction: float = 0.3
    """Fraction of curiosity's `satisfaction_rate` that a think-tick pays.

    Thinking about something takes the edge off wanting to know — but the
    entity thinks on nearly every tick, and paying this every tick is what
    killed curiosity: satisfaction arrives per tick while rebuilding accrues
    per second, so at any cadence the drive loses. The payment is therefore
    capped at curiosity's *overshoot* above its threshold (see
    `ConsciousnessLoop._satisfy_thinking_curiosity`): rumination discharges the
    urgency of curiosity, and only finding something out reduces curiosity
    itself. 0 removes the payment entirely."""


class EmotionConfig(BaseModel):
    """Emotion system configuration."""

    baseline_valence: float = 0.1
    baseline_arousal: float = 0.3
    baseline_dominance: float = 0.5
    decay_rate: float = 0.05
    stability_growth_rate: float = 0.01
    momentum_decay: float = 0.1


class MemoryConfig(BaseModel):
    """Memory system configuration."""

    working_memory_capacity: int = 10

    working_memory_dedupe_threshold: float = 0.8
    """How similar (symmetric content-word overlap, `core/similarity` — the
    same reading the duplicate-goal guard uses) a new working-memory item may
    be to one already held before it refreshes and boosts that item instead of
    adding a copy. Working memory re-enters the prompt every tick, so a
    repeated thought used to occupy several of the ten slots and arrive fresh
    each time, which is one of the ways a belief outlived its cause (finding
    F6). Above 1.0 disables deduplication, since a fraction cannot reach it."""

    episodic_db_path: str = "data/chroma"
    semantic_db_path: str = "data/semantic.db"
    consolidation_interval: float = 300.0
    forgetting_curve_rate: float = 0.01
    importance_threshold: float = 0.3

    onnx_intra_op_threads: int = 1
    """Threads per onnxruntime session for ChromaDB's embedding model.

    Left at onnxruntime's default (0 = auto), ORT sizes its thread pool from
    the visible CPU count and pins each worker to a core; in a container whose
    cpuset it cannot honour, every pin fails and every failure is written to
    stderr — a warning per thread, per session, that ChromaDB's own log level
    does not suppress. Setting the count explicitly makes ORT skip the affinity
    plan entirely, which is onnxruntime's own advice in the error message.

    1 is ample for a 22M-parameter sentence embedder and keeps the cores for
    the rest of the entity. 0 restores onnxruntime's default and the noise with
    it (`prometheus/memory/onnx_threads.py`, docs/OPERATIONS.md §11)."""


class ConsciousnessConfig(BaseModel):
    """Consciousness loop configuration."""

    base_tick_rate: float = 5.0
    """Nominal seconds between ticks. NOT currently read by the loop:
    `_calculate_tick_rate` interpolates purely between `min_tick_rate` and
    `max_tick_rate` by arousal. Documented rather than silently wired, because
    changing the cadence curve changes every run's measured dynamics — see
    docs/DECISIONS.md (Phase 3)."""

    min_tick_rate: float = 1.0
    """Fastest cadence — reached at maximum arousal or with messages waiting."""

    max_tick_rate: float = 30.0
    """Slowest cadence — approached at rest. This is the effective default
    cadence at low arousal, not `base_tick_rate`."""

    llm_call_threshold: float = 0.5

    chat_history_turns: int = 20
    """How many turns of the rolling chat transcript the entity keeps and sends
    with each chat reply (a turn is one message, so 20 ≈ 10 exchanges). The
    transcript rides in the self-state snapshot, so a conversation survives a
    restart. 0 disables history entirely — replies are then written with no
    memory of what was just said."""


class IdentityConfig(BaseModel):
    """Identity configuration."""

    name: str = "Prometheus"
    openness: float = 0.8
    conscientiousness: float = 0.5
    extraversion: float = 0.6
    agreeableness: float = 0.7
    neuroticism: float = 0.3


class GoalsConfig(BaseModel):
    """Goal system configuration — the intentionality layer.

    Goals give wanting an object: drives select goals, goals generate actions,
    and memory retrieval keys on the active goal. Goal records live in their
    own SQLite store; the self-state snapshot carries only references.
    """

    db_path: str = "data/goals.db"
    """SQLite database holding all goal records."""

    max_active_goals: int = 3
    """High novelty may spawn a new goal only while the number of ACTIVE goals
    is below this."""

    review_mode: bool = False
    """When true, newly spawned goals start PENDING and only enter selection
    after being approved via `POST /api/goals/{id}/approve`."""

    spawn_cooldown_ticks: int = 20
    """Minimum ticks between goal spawn attempts, so a high-novelty stretch
    cannot fill every goal slot in consecutive ticks. A spawn suppressed as a
    duplicate restarts this cooldown too — the attempt cost a generation."""

    duplicate_similarity_threshold: float = 0.6
    """A candidate goal whose title, or whose title+description body, overlaps
    a live goal's (active / pending / paused) by at least this fraction is not
    spawned: a model that keeps returning the same spawn payload would
    otherwise fill every slot with near-identical goals that selection then
    thrashes between. Similarity is symmetric content-word overlap, so it
    cannot exceed 1.0 — set this above 1.0 to disable the guard."""

    staleness_weight: float = 0.3
    """How strongly not-recently-selected goals are boosted during selection.
    0 disables staleness rotation."""

    staleness_horizon_ticks: int = 24
    """Ticks of neglect at which the staleness boost saturates."""

    valence_gain: float = 2.0
    """How strongly recent outcome valence scales a goal's selection weight.
    Recent valence averages roughly ±0.2, so a gain of 2.0 moves the selection
    factor within about [0.6, 1.4]."""

    valence_window: int = 5
    """How many recent valence entries count toward selection weight and the
    frustration-pause check. Older frustration fades."""

    pause_valence_threshold: float = -0.1
    """A goal whose mean recent valence drops to or below this is paused —
    sustained frustration takes it out of rotation."""

    min_valence_entries_to_pause: int = 3
    """Frustration-pause requires at least this many recent valence entries,
    so one bad outcome cannot pause a goal."""

    pause_cooldown_ticks: int = 30
    """A frustration-paused goal becomes eligible again after this many ticks
    (its stale frustration has decayed out of the valence window by then)."""

    max_pauses_before_abandon: int = 3
    """A goal frustration-paused this many times is abandoned instead of
    re-activated — repeated failure eventually ends pursuit."""

    competence_deepen_boost: float = 1.5
    """Selection multiplier applied to the most-invested active goal while the
    competence drive is active — high competence deepens rather than wanders."""

    require_execution_evidence: bool = True
    """Whether a next action that asks for something to be RUN (it names
    `execute_code`/`shell`, or its description says run/execute/test/...) can
    only be closed by a successful execution. The entity used to close such a
    step by writing a document describing it, which is finding F2 — 14
    documents, zero executions. False restores the pre-Phase-D behaviour, where
    any tool match closed any step."""

    restatement_overlap_threshold: float = 0.6
    """How much of a written payload must already be the goal's own words
    before that payload stops counting as evidence of progress. The circuit
    breaker's forced `write_file` builds its content out of the goal's title,
    questions and next steps, and the progress heuristic then read it back as
    proof those questions were answered — the goal citing itself. Matches the
    0.6 the other progress heuristics use; above 1.0 disables the guard. The
    write still happens, still satisfies expression, and still records a
    progress entry."""


class DirectivesConfig(BaseModel):
    """The directive channel — user instructions that become goals.

    Chat used to be a dead end for intent: the entity replied and went back to
    whatever it had spawned for itself, so it could be talked to but not
    directed. A message classified as an instruction now becomes a goal with
    `origin="user_directive"`, which bypasses the novelty spawn gate (the user
    asking IS the reason) but not the duplicate guard.
    """

    enabled: bool = True
    """Whether user messages are classified at all. False restores the previous
    behaviour exactly: chat is answered and nothing is ever spawned from it."""

    require_review: bool = False
    """Whether a directive goal is subject to `goals.review_mode`. Off by
    default: the operator asking for something IS the approval, and a directive
    that waits in a pending queue for the same operator to approve is the F1
    failure with an extra click. Turn it on when the chat surface is reachable
    by someone whose instructions should still be reviewed — a directive goal
    then starts PENDING exactly like a self-spawned one. Has no effect while
    `goals.review_mode` is false."""

    min_confidence: float = 0.6
    """A message must be classified as an instruction with at least this
    confidence to become a goal. The same gate applies to both tiers, so
    raising it makes the channel stricter no matter which one answered."""

    selection_boost: float = 3.0
    """Selection multiplier for a directive goal, so what the operator asked for
    shapes the next tick instead of waiting its turn behind a stale
    self-spawned goal. 1.0 removes the boost entirely."""

    boost_horizon_ticks: int = 20
    """Ticks of investment over which the boost decays back to parity. The point
    of the boost is promptness, not permanent priority: a directive that has
    already had 20 ticks of the entity's attention should compete on its merits
    like anything else. 0 makes the boost permanent while the goal lives."""

    max_next_actions: int = 4
    """Cap on next_actions derived from one directive."""

    max_completion_criteria: int = 3
    """Cap on completion criteria derived from one directive. Criteria are
    carried as the goal's open_questions — that list is what the existing
    completion rule already checks (see docs/DECISIONS.md)."""

    max_message_chars: int = 2000
    """How much of a message reaches the classifier and the goal description."""


class BackgroundConfig(BaseModel):
    """The background mind — a default-mode network on its own cadence.

    A separate asyncio task with its own LLM handle that dreams, consolidates
    episodes into the knowledge graph, reflects on identity, and compresses old
    memories. It never touches tools, shell, or the network beyond its own
    inference endpoint: it is a mind, not an agent.

    Cadence knobs are counted in background *cycles*, not consciousness ticks —
    the background mind runs on wall-clock time so its work never couples to
    how fast the foreground happens to be thinking.
    """

    enabled: bool = True
    """Whether the background mind runs at all. False leaves the foreground
    loop completely unchanged."""

    cycle_interval: float = 180.0
    """Seconds between background cycles."""

    start_delay: float = 30.0
    """Seconds to wait after boot before the first cycle, so the entity has
    lived a little before its background mind starts interpreting it."""

    dream_every_cycles: int = 2
    """Compose a dream every N cycles (0 disables scheduled dreams; a high rest
    drive can still request one)."""

    consolidate_every_cycles: int = 3
    """Extract concepts/relations into the knowledge graph every N cycles."""

    identity_every_cycles: int = 8
    """Reflect on identity every M cycles — the plan's slowest, most
    consequential background rhythm."""

    summarize_every_cycles: int = 12
    """Compress old episodes into summary episodes every N cycles."""

    dream_source_episodes: int = 20
    """How many recent episodes a dream draws from."""

    dream_importance: float = 0.4
    """Importance of a stored dream episode — low-moderate, so dreams are
    retrievable without outranking lived experience."""

    consolidation_episodes: int = 20
    """Recent episodes fed to one semantic-consolidation pass."""

    max_concepts_per_cycle: int = 10
    """Cap on concepts written per consolidation pass."""

    max_relations_per_cycle: int = 12
    """Cap on relations written per consolidation pass."""

    knowledge_facts_in_prompt: int = 5
    """Graph facts surfaced in the foreground prompt's knowledge section. 0
    disables the read path (which would re-orphan semantic memory)."""

    knowledge_concepts_in_prompt: int = 6
    """Concepts surfaced alongside those facts."""

    identity_episodes: int = 30
    """Recent episodes analyzed by one identity-reflection pass."""

    max_trait_drift: float = 0.02
    """Hard cap on how far one reflection pass may drift a single Big Five
    trait. Identity changes over weeks, not in one pass."""

    max_interests_per_pass: int = 2
    """Cap on interests added per reflection pass."""

    max_values_per_pass: int = 1
    """Cap on values added per reflection pass — values should be rarer and
    heavier than interests."""

    identity_echo_threshold: float = 0.8
    """How similar (symmetric content-word overlap, `core/similarity`) a
    proposed interest, value, narrative or relationship note may be to the
    reflection prompt's own example text for that field before it is refused as
    an echo of the template rather than a claim about the entity. A live run
    stored the interest "new interest this experience revealed" and the value
    "new value" — the prompt handed straight back (finding F5). Empty and
    placeholder text is refused regardless of this knob; above 1.0 disables
    only the similarity reading, since a fraction cannot reach it."""

    summary_age_seconds: float = 3600.0
    """Only episodes older than this are candidates for compression."""

    summary_min_episodes: int = 30
    """Minimum eligible old episodes before a summary pass runs at all."""

    summary_batch_size: int = 20
    """Episodes compressed into one summary episode."""

    summary_importance: float = 0.55
    """Importance of a summary episode — above a dream, since it stands in for
    many real experiences."""

    delete_compressed_episodes: bool = True
    """Delete the originals a summary replaces (that is what keeps retrieval
    sharp). Their full content is recorded in the `background.summary` event
    first, so the JSONL log remains the forensic record."""


class PersistenceConfig(BaseModel):
    """Self-state persistence configuration.

    The self-state snapshot is what makes the entity survive its own restarts:
    drive levels, emotional state, identity, working memory, the tick counter
    and (from Phase 2 on) goal references.
    """

    enabled: bool = True
    """Whether self-state is snapshotted to disk and restored on boot."""

    path: str = "data/self_state.json"
    """Snapshot file. Written atomically (temp file + rename)."""

    snapshot_interval_ticks: int = 12
    """Snapshot every N consciousness ticks. 0 disables interval snapshots
    (shutdown and risky-operation snapshots still happen)."""

    snapshot_before_risky_ops: bool = True
    """Snapshot immediately before tools that can hang, crash the process, or
    change the world (see `RISKY_TOOLS`), so a hard kill loses at most the
    action itself."""

    fresh_start: bool = False
    """Ignore any existing snapshot and boot with a clean self. The existing
    snapshot is preserved on disk under a `.superseded-<timestamp>` name."""


class SafetyConfig(BaseModel):
    """Safety rails — the in-repo half of containment.

    The other half is host-level and lives outside this repo: Tailscale ACLs
    restricting the LXC to the two vLLM ports, the SSH forced-command wrapper,
    nightly Proxmox snapshots, off-box log shipping and a cron watchdog. See
    `docs/OPERATIONS.md` for what the operator must configure there — these
    knobs are only what the process itself can enforce.
    """

    rate_limit_enabled: bool = True
    """Whether the action rate limiter is enforced. False still counts actions
    (so the logs and `/api/safety` stay truthful) but never refuses one."""

    max_actions_per_hour: int = 60
    """Ceiling on meaningful tool actions (see `MEANINGFUL_TOOLS`) inside one
    rolling window. Reaching it substitutes a forced REST for the action, with
    a `safety.rate_limited` event. 0 means the entity may think but never act."""

    window_seconds: float = 3600.0
    """The rolling window `max_actions_per_hour` is measured over. It is one
    hour by default, which is where that field's name comes from — shortening
    this rescales the cap accordingly (30 actions per 1800s is the same rate)."""

    kill_file_enabled: bool = True
    """Whether the kill file is honoured. Disabling it removes the manual brake
    the host watchdog uses; do not disable it on the LXC."""

    kill_file_path: str = "data/STOP"
    """The manual brake: `touch data/STOP` and the entity snapshots its
    self-state and halts cleanly at the top of the next tick. Anything written
    into the file is recorded in the `safety.kill_file` event, so a watchdog can
    say why it stopped the entity. Delete the file and restart to resume."""


class ServerConfig(BaseModel):
    """API server configuration.

    The Observer API is **unauthenticated**: anything that can reach it can
    talk to the entity (`POST /api/chat`), approve or reject its goals, and
    mutate drive and consciousness config at runtime (`POST /api/config`).
    That is why `host` defaults to loopback — see the docstring below and
    `docs/OPERATIONS.md` §8.
    """

    host: str = "127.0.0.1"
    """Address the API server binds. Loopback by default: the API has no
    authentication, so binding it to a reachable interface hands control of
    the entity to anyone who can route to the port. Override deliberately —
    `server.host` here or `prometheus start --host` — and only to an address
    already protected by something else (the tailscale interface behind an
    ACL, or a reverse proxy that authenticates). Binding `0.0.0.0` on the LXC
    publishes the entity's controls to every interface it has."""

    port: int = 8000
    """TCP port for the API and the `/ws/consciousness` WebSocket."""

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    """Origins the browser Observer may call from (the Vite dev server by
    default). CORS is a browser-side control, not access control: it does not
    restrict `curl`, which is what `host` is for."""


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    event_log_path: str = "logs/events.jsonl"
    structured: bool = True

    rotate_per_boot: bool = True
    """Give each boot its own event log, derived from `event_log_path`.

    On (the default), a boot writes `logs/events-<UTC stamp>.jsonl` instead of
    appending to `logs/events.jsonl`, so one file is one run. Off, every boot
    appends to the configured path — which is what produced a single archived
    log silently containing an entire night across eight boots.

    `prometheus analyze` takes several paths, a glob or a directory and merges
    them chronologically, so the whole night still reads as one report; its
    default argument (`logs/events*.jsonl`) matches both the rotated files and
    a pre-rotation single log. Anything that watches a fixed filename — the
    watchdog's heartbeat `stat`, a `tail -f` — must follow the newest match
    instead (docs/OPERATIONS.md §6)."""


class SearchConfig(BaseModel):
    """Search and page-fetch configuration."""

    provider: str = "brave"
    brave_api_key: str = ""
    max_results: int = 5
    country: str = "us"
    search_lang: str = "en"
    fetch_max_chars: int = 4000

    fetch_block_ticks: int = 100
    """How long a URL that failed to fetch stays blocked, in ticks.

    A failed `web_fetch` is remembered in the loop's existing failed-command
    memory under its normalized URL, which both warns the entity in its next
    perception summary and refuses a re-fetch of the same page for this many
    ticks (the refusal is a `tool.fetch_suppressed` event, and the entity is
    told why in the same words). Ticks rather than seconds because what is
    being bounded is *retries* — at most one fetch happens per tick — and
    because that is the clock the failure memory already keeps.

    The block also ends early if the failure ages out of the 10-entry failure
    memory, so this is a ceiling, not a guarantee. 0 disables blocking
    entirely; failures are still recorded, so the warnings survive."""


class VMConfig(BaseModel):
    """VM/Shell access configuration."""

    enabled: bool = False
    ssh_host: str = ""
    ssh_user: str = "prometheus"
    ssh_key_path: str = "~/.ssh/prometheus_vm_key"
    ssh_port: int = 22
    timeout: float = 30.0
    max_output_chars: int = 8000


class PrometheusConfig(BaseModel):
    """Root configuration for Prometheus."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    drives: DrivesConfig = Field(default_factory=DrivesConfig)
    emotions: EmotionConfig = Field(default_factory=EmotionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    consciousness: ConsciousnessConfig = Field(default_factory=ConsciousnessConfig)
    identity: IdentityConfig = Field(default_factory=IdentityConfig)
    goals: GoalsConfig = Field(default_factory=GoalsConfig)
    directives: DirectivesConfig = Field(default_factory=DirectivesConfig)
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    vm: VMConfig = Field(default_factory=VMConfig)


def load_config(config_path: str | Path = "config.yaml") -> PrometheusConfig:
    """Load configuration from a YAML file with environment variable interpolation.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Validated PrometheusConfig instance.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValueError: If referenced environment variables are not set.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            f"Copy config.example.yaml to config.yaml and configure it."
        )

    with open(config_path) as f:
        raw_config = yaml.safe_load(f) or {}

    interpolated = _interpolate_env_vars(raw_config)
    return PrometheusConfig(**interpolated)
