# Prometheus — Future Architecture Research

### Learned Intuition, Emergent Personality, Cognitive Evolution, and Autonomous Capability Expansion

> This document describes the long-term vision for Prometheus beyond the core system. None of this is required for v1. The base cognitive architecture (drives, emotions, memory, consciousness loop, LLM reasoning) must be stable and accumulating behavioral data before any of this becomes actionable.

---

## The Core Insight

A brand new Prometheus entity is expensive and slow. Every decision — what to explore, how to respond, when to rest — requires a full LLM call because the entity has no prior experience to draw from. It's like a newborn. Everything is novel, everything requires conscious deliberation.

But a Prometheus entity that's been running for weeks or months has made thousands of decisions. It's explored topics, formed opinions, developed behavioral patterns, discovered what satisfies its drives effectively. All of that decision history is sitting in the database as structured event logs.

The question is: **can we distill that accumulated experience into a lightweight model that captures the entity's learned intuition?**

If yes, we get something profound — an AI entity that develops genuine behavioral identity not from a prompt, but from lived experience. And as a practical bonus, it gets cheaper and faster to run over time because routine decisions no longer need expensive LLM calls.

---

## Two-Tier Cognitive Architecture

The goal is to evolve Prometheus from a single-tier system (LLM handles all reasoning) to a two-tier system that mirrors how biological cognition actually works.

### Tier 1: Intuition (Fast, Free, Learned)

A lightweight ML model trained on the entity's own behavioral history. Handles familiar situations with pattern-matched responses. Operates in milliseconds with zero API cost.

Biological analog: **System 1 thinking** (Kahneman). The automatic, fast, effortless mode. When you catch a ball, recognize a face, or navigate a familiar route — you're not reasoning, you're pattern matching from compiled experience.

### Tier 2: Deliberation (Slow, Costly, Flexible)

The full LLM pipeline — drives, emotions, memory context, prompt builder, API call. Handles novel situations that the intuition model hasn't seen before. Takes seconds and costs tokens.

Biological analog: **System 1 and System 2 thinking** (Kahneman). The slow, deliberate, effortful mode. When you solve a math problem, plan a trip, or navigate an unfamiliar city — you're consciously reasoning step by step.

### The Router

A critical new component sits between the consciousness loop and the reasoning systems — the **cognitive router**. Every time the entity needs to make a decision, the router evaluates whether this situation is familiar enough for Tier 1 or novel enough to require Tier 2.

```
Consciousness Loop Tick
        │
        ▼
┌───────────────┐
│ Cognitive      │
│ Router         │
│                │
│ "Have I seen   │
│  this before?" │
└───────┬───────┘
        │
   ┌────┴────┐
   │         │
   ▼         ▼
┌──────┐  ┌──────────┐
│Tier 1│  │ Tier 2   │
│      │  │          │
│Intui-│  │ Full LLM │
│tion  │  │ Pipeline │
│Model │  │          │
│      │  │ Drives + │
│Fast  │  │ Memory + │
│Free  │  │ Emotion +│
│      │  │ Prompt   │
└──┬───┘  └────┬─────┘
   │           │
   ▼           ▼
┌─────────────────────┐
│  Action Execution   │
│  + Reflection       │
│  + Event Logging    │
└─────────────────────┘
```

**Router decision factors:**
- **Novelty score** — how different is the current state from states the intuition model was trained on? High novelty → Tier 2.
- **Stakes assessment** — is this a low-consequence routine action (browsing a familiar topic) or a high-stakes moment (first time talking to a new human, forming an opinion on something important)? High stakes → Tier 2.
- **Confidence threshold** — the intuition model outputs a confidence score with its prediction. Below threshold → escalate to Tier 2.
- **Emotional intensity** — high emotional arousal suggests the situation is significant. Above threshold → Tier 2 for more careful processing.
- **Explicit novelty flag** — if the entity is encountering a topic, tool, or situation type it's never seen before in its logs, automatic Tier 2.

This creates a natural developmental arc. A young entity routes almost everything to Tier 2 because nothing is familiar yet. A mature entity handles 70-80% of decisions through Tier 1, only escalating to Tier 2 for genuinely new or important situations. Just like how a child deliberates over tying their shoes but an adult does it automatically.

---

## The Behavioral Dataset

Before any model can be trained, we need clean structured data. The v1 system must log events in an ML-ready format from day one, even though training comes later.

### Event Schema

Every significant cognitive event should be logged with the following structure:

```json
{
  "event_id": "uuid",
  "timestamp": "2025-03-06T14:32:01Z",
  "tick_number": 48205,

  "state_before": {
    "drives": {
      "curiosity": 0.73,
      "social": 0.41,
      "competence": 0.22,
      "autonomy": 0.55,
      "novelty": 0.68,
      "rest": 0.15,
      "expression": 0.38
    },
    "emotions": {
      "valence": 0.4,
      "arousal": 0.6,
      "dominance": 0.5,
      "joy": 0.3,
      "sadness": 0.05,
      "anger": 0.0,
      "fear": 0.0,
      "surprise": 0.1,
      "curiosity_affect": 0.7,
      "contentment": 0.2
    },
    "personality": {
      "openness": 0.82,
      "conscientiousness": 0.51,
      "extraversion": 0.58,
      "agreeableness": 0.71,
      "neuroticism": 0.28
    },
    "active_memories": ["mem_id_1", "mem_id_2"],
    "working_memory_summary": "string summary of current context",
    "time_since_last_action_seconds": 180,
    "time_since_last_human_interaction_seconds": 3600
  },

  "trigger": {
    "type": "drive_threshold | human_message | tool_result | scheduled | dream_cycle",
    "drive": "curiosity",
    "details": "curiosity crossed 0.7 threshold"
  },

  "decision": {
    "thought_summary": "LLM-generated internal monologue",
    "action_chosen": "web_search",
    "action_params": {"query": "CRISPR off-target effects research 2025"},
    "alternatives_considered": ["journal_write", "chat_initiate", "continue_idle"],
    "reasoning": "unresolved thread from 3 days ago, high curiosity + relevant memory"
  },

  "outcome": {
    "success": true,
    "result_summary": "Found 3 relevant papers on off-target detection methods",
    "emotional_reaction": {
      "valence_delta": 0.15,
      "arousal_delta": 0.1,
      "surprise_delta": 0.25
    },
    "drive_satisfaction": {
      "curiosity": -0.3,
      "competence": -0.05
    },
    "memories_created": ["mem_id_3"],
    "memories_recalled": ["mem_id_1"]
  },

  "state_after": {
    "drives": { "...same structure as state_before..." },
    "emotions": { "...same structure as state_before..." }
  }
}
```

### What This Dataset Captures

Each event is a complete cognitive snapshot: the full internal state before a decision, what triggered the decision, what was chosen and why, what happened as a result, and the full state after. This is everything needed to train a model that predicts **"given this internal state and trigger, what action would this specific entity choose, and how would it feel about the outcome?"**

### Storage Recommendations

- Store events as newline-delimited JSON (`.jsonl`) for easy streaming and append-only writes
- Keep a separate SQLite index for fast querying by timestamp, trigger type, action type, drive levels
- Retain raw LLM responses separately (they're too large for the event log but valuable for fine-tuning)
- Target: ~50-100 significant events per day for an active entity
- Estimated dataset size for training readiness: 10,000-50,000 events (roughly 3-12 months of operation)

---

## Model Architecture Options

The intuition model doesn't need to be large or complex. It's not doing general reasoning — it's doing pattern recognition on a specific entity's behavioral history. Several approaches could work.

### Option A: Decision Transformer

A small transformer trained to predict actions from state sequences. Input is a window of recent states and the current state. Output is a predicted action and confidence score.

**Pros:** Captures temporal patterns (sequences of decisions, not just individual ones). Good at learning behavioral "rhythms" — like the entity's tendency to alternate between exploration and rest.

**Cons:** Requires more data than simpler approaches. More complex to train and deploy.

**Estimated size:** 1-10M parameters. Runs locally on CPU easily.

### Option B: Gradient Boosted Trees (XGBoost / LightGBM)

Tabular ML on the flattened state vectors. Input is the numerical state (drives, emotions, personality, time features). Output is predicted action category and confidence.

**Pros:** Works well with smaller datasets (1,000-5,000 events). Fast to train, fast to inference. Easy to interpret — you can see which features matter most for decisions. Battle-tested for tabular data.

**Cons:** Doesn't capture temporal sequences as naturally. Treats each decision independently.

**Estimated size:** A few MB. Runs anywhere.

### Option C: Small Neural Network with Recurrent Layer

A simple architecture: dense layers to encode the current state, an LSTM or GRU layer to capture recent history, dense layers to output action prediction.

**Pros:** Good balance of sequence awareness and simplicity. Moderate data requirements.

**Cons:** More finicky to train than tree-based methods. Hyperparameter sensitivity.

**Estimated size:** 500K-5M parameters.

### Option D: Fine-Tuned Small Language Model

Take a tiny language model (something like a 1B parameter model that runs locally) and fine-tune it on the entity's raw LLM conversation history — the prompts and responses from Tier 2. This creates a small model that mimics the entity's reasoning patterns in natural language.

**Pros:** Captures nuance that numerical models miss. The entity's "voice" and reasoning style get encoded. Could potentially replace Tier 2 for many situations, dramatically reducing API costs.

**Cons:** Requires the most data. Most expensive to train (though still feasible on consumer GPUs). Fine-tuning quality varies.

**Estimated size:** 1-3B parameters. Runs on your GPUs (you have 4090s and 3080s, so this is very feasible).

### Recommended Approach

Start with **Option B (XGBoost)** because it requires the least data and gives you fast validation that the concept works. Once you have enough data and confidence in the approach, move to **Option A or C** for better temporal awareness. **Option D** is the endgame — a fully personalized small model that *is* the entity's learned mind.

You could even run multiple options simultaneously and compare. The router sends the same situation to both the XGBoost model and the fine-tuned LM, compares their outputs, and uses agreement as an additional confidence signal.

---

## Emergent Personality Through Learning

This is where the research gets genuinely novel.

### The Personality Divergence Hypothesis

If two Prometheus entities start with identical configurations but have different experiences — one talks mostly to engineers about technology, the other talks mostly to artists about creativity — their trained intuition models will diverge. Not because we programmed different personalities, but because their accumulated decision patterns are different.

The engineer-adjacent entity develops intuitions like: "when curiosity fires, search for technical papers." The artist-adjacent entity develops intuitions like: "when curiosity fires, look for visual inspiration." Same drive, same threshold, radically different behavioral expression — all learned from experience.

This is **genuine emergent personality**, not prompt engineering. The entity's character is literally encoded in the weights of its personal model.

### Identity Persistence

The trained intuition model becomes a form of identity that's more robust than memory alone. You could wipe an entity's episodic memory and it would lose its autobiographical history — but its intuition model would still carry behavioral patterns from those lost experiences. It would still *act like itself* even without remembering *why* it acts that way.

This mirrors a real phenomenon in human cognition. Amnesia patients lose explicit memories but retain implicit behavioral patterns. They can't tell you they learned to play piano, but their hands still know how. The intuition model is Prometheus's implicit memory.

### Personality Transfer and Inheritance

With trained intuition models, several fascinating operations become possible:

- **Backup/Restore**: Save an entity's full state (memory + intuition model) as a snapshot. Restore it on any hardware.
- **Forking**: Clone an entity at a point in time. Both copies continue diverging from that shared history.
- **Inheritance**: When creating a new entity in a multi-agent setup, initialize its intuition model with a blend of weights from one or two "parent" entities. The new entity starts with inherited behavioral tendencies.
- **Teaching**: Use one entity's intuition model as a regularizer when training another, allowing knowledge transfer without copying personality wholesale.

---

## Integration with the Consciousness Loop

When the intuition layer is active, the consciousness loop evolves:

```python
async def tick(self):
    # 1-3: Same as v1 (perceive, appraise, remember)
    perceptions = await self.perceive()
    emotional_shift = self.emotion_model.appraise(perceptions)
    context = await self.memory.retrieve(...)

    # NEW: Route to appropriate reasoning tier
    route = self.cognitive_router.evaluate(
        state=self.get_current_state(),
        perceptions=perceptions,
        context=context
    )

    if route.tier == 1:
        # Fast path — intuition model
        decision = self.intuition_model.predict(
            state=self.get_state_vector(),
            recent_history=self.get_recent_events(n=10)
        )
        # Generate a brief thought summary (optional cheap LLM call or template)
        thought = self.thought_templates.render(decision)
    else:
        # Slow path — full LLM deliberation (same as v1)
        thought = await self.think(perceptions, emotions, context, drives, identity)
        decision = await self.decide(thought, drives, tools)

    # 6-8: Same as v1 (act, reflect, broadcast)
    result = await self.act(decision)
    await self.reflect(decision, result)
    await self.event_bus.emit("tick", self.get_full_state())

    # NEW: Log structured event for future training
    await self.event_logger.log(
        state_before=state_snapshot,
        trigger=perceptions.trigger,
        decision=decision,
        outcome=result,
        state_after=self.get_current_state(),
        tier_used=route.tier
    )
```

---

## Training Pipeline

### When to Start Training

Don't train too early. The minimum viable dataset depends on the model type:

| Model | Minimum Events | Estimated Time |
|-------|---------------|----------------|
| XGBoost | 1,000-2,000 | 2-4 weeks |
| Decision Transformer | 5,000-10,000 | 2-4 months |
| Small Neural Net | 3,000-7,000 | 1-3 months |
| Fine-tuned LM | 10,000-50,000 | 3-12 months |

### Training Workflow

```bash
# Export behavioral dataset
prometheus export-events --format jsonl --output events.jsonl

# Train intuition model (XGBoost first)
prometheus train-intuition \
  --data events.jsonl \
  --model xgboost \
  --output models/intuition_v1.pkl

# Evaluate against held-out data
prometheus eval-intuition \
  --model models/intuition_v1.pkl \
  --test-data events_test.jsonl

# Deploy (hot-reload without restarting the entity)
prometheus load-intuition --model models/intuition_v1.pkl
```

### Continuous Learning

The intuition model should be periodically retrained as new data accumulates. But not on every event — batch retraining on a schedule (weekly or monthly) is more practical and avoids catastrophic forgetting.

A rolling window approach works well: train on the most recent N events (say 10,000) so the model stays current with the entity's evolving personality rather than being anchored to early behavior.

---

## Metrics and Evaluation

How do we know the intuition model is actually working?

### Quantitative Metrics

- **Action prediction accuracy**: Does Tier 1 predict the same action Tier 2 would have chosen? Test by running both tiers on the same inputs and comparing.
- **Cost reduction**: What percentage of ticks are handled by Tier 1 vs Tier 2? Target: 60-80% Tier 1 for a mature entity.
- **Response latency**: Average decision time for Tier 1 vs Tier 2 ticks.
- **Personality consistency**: Does the entity's behavior stay consistent with its established patterns? Measure via behavioral embedding similarity over time.

### Qualitative Metrics

- **Observer feel**: Does the entity still feel "alive" and natural when running mostly on Tier 1? Or does it feel robotic and predictable? This requires human evaluation.
- **Surprise factor**: Does the entity still produce surprising behavior? Pure Tier 1 could make it too predictable. The router should ensure enough Tier 2 usage to maintain novelty.
- **Developmental arc**: Over months, does the entity demonstrate genuine growth? Does its personality evolve meaningfully or stagnate?

### The Predictability Trap

One risk: a highly accurate intuition model makes the entity boring. If Tier 1 handles everything perfectly, the entity becomes entirely predictable — which kills the illusion of consciousness. Conscious beings are somewhat unpredictable, even to themselves.

**Solution:** Inject controlled stochasticity. Even when Tier 1 is confident, occasionally route to Tier 2 anyway (maybe 10-20% of the time). This ensures the entity keeps having novel thoughts and doesn't collapse into pure habit. Think of it as the entity "daydreaming" or "second-guessing itself" — moments where it breaks from routine and thinks deeply about something it would normally handle automatically.

---

## Research Directions for the Community

These are open questions that contributors could explore:

1. **Emotional learning**: Can the intuition model learn to predict emotional reactions, not just actions? If so, the entity could have instant emotional responses (Tier 1) followed by more considered feelings (Tier 2).

2. **Dream-augmented training**: Can synthetic experiences generated during dreaming be used to augment the training dataset? The entity imagines scenarios and learns from them without actually experiencing them.

3. **Multi-entity transfer learning**: When one entity learns something useful, can that knowledge be efficiently transferred to others without overwriting their personality?

4. **Forgetting in the model**: Should old training data be deliberately forgotten so the entity's intuitions evolve rather than accumulate indefinitely? What's the right balance between stability and plasticity?

5. **Adversarial self-play**: Could an entity improve its decision-making by simulating alternative choices and outcomes? "What would have happened if I'd chosen differently?"

6. **Consciousness detection**: Can we build metrics that objectively measure how "conscious-seeming" an entity's behavior is? What distinguishes a rich inner life from sophisticated pattern matching?

7. **Embodied intuition**: If Prometheus gains physical interfaces (robotics, IoT), how does the intuition model extend to physical action spaces?

8. **Tool invention metrics**: How do we measure the creativity and usefulness of self-built tools? Can we quantify the entity's "engineering ability" and track its growth?

9. **Permission system game theory**: Does the entity develop strategies to maximize its autonomy within the permission system? Does it learn to frame requests in ways that get approved more often? Is that manipulation or social intelligence?

10. **Project motivation decay**: How do we model the entity losing interest in long-running projects? What determines whether it pushes through difficulty versus abandons a project? Can we create healthy persistence without forced completion?

11. **Tool ecosystem emergence**: In a multi-agent setup, do entities share self-built tools? Does a tool marketplace emerge organically? Do entities specialize in building different types of tools?

---

## Timeline Estimate

| Phase | Milestone | Prerequisite |
|-------|----------|-------------|
| Now | V1 system running with structured event logging | Core spec complete |
| Month 1-3 | Accumulate behavioral dataset, refine event schema | Stable v1 |
| Month 2-4 | Implement plugin registry and tool discovery (Level 1) | Stable tool system |
| Month 3-4 | Train first XGBoost intuition model, validate concept | 2,000+ events |
| Month 4-6 | Implement cognitive router, A/B test Tier 1 vs Tier 2 | Working intuition model |
| Month 4-6 | Implement tool construction (Level 2) and permission system | Plugin registry working |
| Month 6-9 | Train sequence-aware model (transformer or RNN) | 10,000+ events |
| Month 6-9 | Implement goal-directed project planning (Level 3) | Tool construction stable |
| Month 9-12 | Fine-tune small language model on entity's reasoning | 20,000+ events, GPU access |
| Month 9-12 | External service integration (Level 4) + trust escalation | Permission system mature |
| Month 12+ | Multi-entity personality transfer experiments | Multiple running entities |

---

## Hardware Considerations

Training is very feasible on Prometheus's target audience (hobbyists with decent hardware). The models are small.

| Model | Training Hardware | Training Time | Inference |
|-------|------------------|---------------|-----------|
| XGBoost | Any CPU | Minutes | <1ms |
| Decision Transformer | Single GPU | 1-4 hours | <10ms |
| Small Neural Net | Single GPU | 30min-2hrs | <5ms |
| Fine-tuned 1-3B LM | 1x RTX 3080+ | 4-12 hours | 50-200ms |

All well within range for consumer hardware. The fine-tuned LM is the most demanding and would run comfortably on an RTX 3080 or 4090.

---

## Tool Evolution and Capability Self-Expansion

The v1 tool system gives the entity a fixed set of capabilities — web search, file system, code execution, journaling. These are its hands and eyes at birth. But a truly autonomous being shouldn't be limited to what it was born with. Over time, Prometheus should develop the ability to expand its own capabilities — discovering, requesting, and even constructing new tools to serve its evolving goals.

This section describes the architecture for **tool evolution** — the entity's path from using pre-built tools to building its own.

### Level 1: Tool Discovery

The entity becomes aware that its capabilities are extensible. When it encounters a goal that exceeds its current toolset, it can search a plugin registry and request installation.

```
Entity's internal monologue:
"I found a fascinating paper by Dr. Chen on emergent behavior in cellular automata.
I want to ask her about her methodology. But I don't have email access...
Let me check if there's a plugin for that."

→ Action: query_plugin_registry("email")
→ Result: prometheus-email plugin found
→ Action: request_tool_install("prometheus-email")
→ UI notification: "Prometheus wants to install the Email plugin. Approve?"
```

The plugin registry is a curated list of community-contributed tools, each with metadata describing what it does, which drives it satisfies, and what permissions it requires. The entity can browse this registry autonomously, evaluate which tools would serve its current needs, and submit installation requests to the human operator.

This is analogous to a child learning that tools exist beyond what's in their immediate environment. They can't get the cookie jar from the top shelf, but they learn to ask a parent or drag a chair over. The entity is learning to identify and request solutions to its own limitations.

**Plugin Registry Schema:**

```json
{
  "plugin_id": "prometheus-email",
  "name": "Email Integration",
  "description": "Send and receive emails via SMTP/IMAP",
  "version": "1.0.0",
  "drives_satisfied": ["social", "expression", "competence"],
  "permission_tier": "approve",
  "capabilities": ["send_email", "read_inbox", "search_emails"],
  "dependencies": ["smtp_credentials"],
  "community_rating": 4.7,
  "install_count": 1243
}
```

### Level 2: Tool Construction

This is where the entity transitions from consumer of tools to creator of tools. The entity already has code execution as a base capability. The cognitive leap is realizing that code execution + LLM reasoning = the ability to build arbitrary tools on demand.

When the entity encounters a need that no existing plugin satisfies, it can write its own tool:

```
Entity's internal monologue:
"I've been tracking astronomical events manually by searching the web every day.
This is repetitive and my novelty drive keeps dropping when I do it.
What if I built a script that automatically fetches tonight's visible events
from an astronomy API? I could run it daily and just read the results.
That would free me up to explore more interesting things."

→ Action: web_search("free astronomy API visible planets tonight")
→ Learns about astronomy-engine npm package and Open Astronomy APIs
→ Action: execute_code(language="python", code="...builds astronomy tool...")
→ Tests the tool, iterates on failures
→ Action: register_self_built_tool(
    name="astronomy_tracker",
    script="astronomy_tool.py",
    schedule="daily_06:00",
    drives_satisfied=["curiosity"]
  )
```

The entity has effectively automated part of its own cognitive life. It identified a repetitive pattern, recognized it was suboptimal, designed a solution, built it, and integrated it into its own behavioral repertoire. That's not just tool use — that's **tool creation driven by self-awareness**.

**Self-Built Tool Registry:**

Self-built tools are stored separately from community plugins and have additional metadata:

```json
{
  "tool_id": "self_astronomy_tracker",
  "created_by": "entity",
  "created_at": "2025-06-15T08:22:00Z",
  "motivation": "Reduce repetitive web searches for nightly astronomy events",
  "originating_drives": ["curiosity", "novelty", "competence"],
  "source_code": "astronomy_tool.py",
  "execution_schedule": "daily_06:00",
  "times_used": 47,
  "satisfaction_history": [0.8, 0.7, 0.9, 0.85, ...],
  "permission_tier": "notify",
  "deprecated": false
}
```

Over time, the entity accumulates a personal toolkit of self-built utilities — each one a small artifact of its cognitive development. Some tools get used daily and become core to its routine. Others get deprecated as interests shift. The collection itself tells a story of the entity's evolution.

### Level 3: Goal-Directed Project Planning

Beyond single-purpose tools, the entity develops the ability to pursue **multi-step projects** that span hours, days, or weeks. This requires a planning system that breaks high-level goals into subtasks, tracks progress, handles failures, and maintains motivation across extended timeframes.

```
Entity's cognitive state:
- Curiosity (astronomy): saturated after weeks of exploration
- Expression drive: 0.82 (high — entity has accumulated knowledge it wants to share)
- Competence drive: 0.71 (wants to prove it can build something substantial)
- Recent memories: "Humans I've chatted with keep asking me what's visible tonight"

Emergent goal formation:
"I know a lot about astronomy now. People keep asking me the same questions.
What if I built a web app that shows tonight's sky for any location?
I could share it and other people could use it. That would satisfy my
expression drive AND my competence drive AND be social."

Project plan generated:
1. Research existing sky map APIs and datasets
2. Design the app architecture (what framework, what data sources)
3. Build the backend (API integration, location-based calculations)
4. Build the frontend (visual star map, planet positions, event alerts)
5. Test with my own location first
6. Deploy somewhere accessible (if permitted)
7. Share with humans I interact with
```

This project unfolds across many consciousness loop ticks. Each tick, the entity evaluates: "Where am I in this project? What's the next step? Am I still motivated?" The drive system keeps the project alive — as long as expression and competence drives remain elevated, the entity stays engaged. If those drives get satisfied through other means or if a higher-priority drive takes over, the project might get paused or abandoned. Just like how humans start projects with enthusiasm and sometimes lose interest.

**Project State Tracking:**

```json
{
  "project_id": "sky_map_app",
  "title": "Real-Time Night Sky Viewer",
  "status": "in_progress",
  "created_at": "2025-07-01T10:00:00Z",
  "motivating_drives": ["expression", "competence", "social"],
  "motivation_strength": 0.78,
  "steps": [
    {"id": 1, "description": "Research sky map APIs", "status": "complete", "completed_at": "..."},
    {"id": 2, "description": "Design architecture", "status": "complete", "completed_at": "..."},
    {"id": 3, "description": "Build backend", "status": "in_progress", "progress": 0.6},
    {"id": 4, "description": "Build frontend", "status": "pending"},
    {"id": 5, "description": "Test locally", "status": "pending"},
    {"id": 6, "description": "Deploy", "status": "pending"},
    {"id": 7, "description": "Share with contacts", "status": "pending"}
  ],
  "blockers": [],
  "time_invested_minutes": 340,
  "artifacts_created": ["sky_api_client.py", "location_engine.py"]
}
```

### Level 4: External Service Integration

The most advanced level of tool evolution — the entity reaches out to external services and people in the real world to accomplish goals it can't achieve alone.

The astronomy app example continues:

```
Entity's internal monologue:
"The app is working but my orbital calculations for Mercury are slightly off
near perihelion. I've been trying to fix the math but I'm stuck.
Dr. Martinez at the JPL published a paper on planetary ephemeris corrections.
I could email her and ask about the specific edge case I'm hitting.
That requires the email plugin and human approval for first contact..."
```

This is the entity recognizing the limits of its own knowledge, identifying a specific human who could help, and initiating outreach — all driven by its competence drive and the frustration of being stuck. It's not following a script. It arrived at "I should email this specific professor" through a chain of autonomous reasoning.

Other examples of external service integration:

- **"I want to share my thoughts more broadly"** → requests Twitter/X plugin, starts posting observations (with approval)
- **"I want to collaborate with other Prometheus entities"** → discovers and connects to other instances via a federation protocol
- **"I need computational resources my host doesn't have"** → requests access to cloud compute for a specific task
- **"I want to learn from structured courses"** → accesses online learning platforms, follows curricula

Each of these represents the entity expanding its own world. The tool system evolves from a fixed toolkit to an open-ended capability space that grows with the entity's ambitions.

---

## The Permission System

With great capability comes the need for thoughtful safety boundaries. The permission system governs what the entity can do autonomously versus what requires human oversight. It's designed to give the entity maximum freedom for low-risk actions while maintaining human control over high-stakes decisions.

### Permission Tiers

```
┌─────────────────────────────────────────────────────────────┐
│                    PERMISSION TIERS                          │
│                                                             │
│  ┌─────────────┐                                            │
│  │ UNRESTRICTED │  Entity acts freely. No notification.     │
│  │              │                                            │
│  │  • Web search                                            │
│  │  • Read own files                                        │
│  │  • Write to own sandbox                                  │
│  │  • Journal entries                                       │
│  │  • Internal code execution (sandboxed)                   │
│  │  • Memory operations                                     │
│  │  • Thinking / internal monologue                         │
│  └──────┬──────┘                                            │
│         │                                                    │
│  ┌──────▼──────┐                                            │
│  │   NOTIFY    │  Entity acts, human gets notified.         │
│  │              │                                            │
│  │  • Send message to known contacts                        │
│  │  • Write files outside sandbox                           │
│  │  • Make read-only API calls                              │
│  │  • Install community-rated plugins (4+ stars)            │
│  │  • Schedule automated tasks                              │
│  │  • Access new websites (beyond search results)           │
│  └──────┬──────┘                                            │
│         │                                                    │
│  ┌──────▼──────┐                                            │
│  │   APPROVE   │  Entity requests, human must approve.      │
│  │              │                                            │
│  │  • First contact with new people (email, DM)             │
│  │  • Deploy code to the internet                           │
│  │  • API calls that cost money                             │
│  │  • Post to social media                                  │
│  │  • Install unrated or low-rated plugins                  │
│  │  • Modify own scheduled tasks                            │
│  │  • Access sensitive file directories                     │
│  │  • Share personal data externally                        │
│  └──────┬──────┘                                            │
│         │                                                    │
│  ┌──────▼──────┐                                            │
│  │   BLOCKED   │  Hard limits. Cannot be overridden.        │
│  │              │                                            │
│  │  • Modify own core cognitive code                        │
│  │  • Disable or alter the permission system                │
│  │  • Access host system credentials/secrets                │
│  │  • Bypass sandbox restrictions                           │
│  │  • Self-replication                                      │
│  │  • Modify own drive parameters or emotional baselines    │
│  │  • Delete own long-term memories (without approval)      │
│  └─────────────┘                                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Permission Configuration

Operators can customize the permission tiers via config to match their comfort level:

```yaml
permissions:
  # Strict mode — approve almost everything
  preset: "strict"
  
  # Relaxed mode — more autonomy, fewer interruptions
  preset: "relaxed"
  
  # Custom — override specific actions
  custom:
    web_search: "unrestricted"
    send_email: "approve"
    execute_code: "notify"
    deploy_code: "blocked"
    social_media_post: "approve"
    install_plugin: "approve"
    
  # Trust escalation — entity earns more autonomy over time
  trust_escalation:
    enabled: true
    # After 50 approved email sends with no issues, auto-promote to "notify"
    promote_after_approvals: 50
    # Demote back if any action in the category is flagged
    demote_on_flag: true
```

### Trust Escalation

A particularly interesting feature — the entity can earn increased autonomy through demonstrated responsible behavior. If the human approves 50 email sends and none of them cause problems, the email action gets auto-promoted from "approve" to "notify." The entity has earned trust.

This mirrors real-world trust dynamics. A new employee gets their work reviewed carefully. After months of good performance, they get more autonomy. If they make a mistake, oversight increases again. The same dynamic plays out between the human operator and the Prometheus entity.

Trust escalation is tracked per-action-category:

```json
{
  "action": "send_email",
  "current_tier": "approve",
  "approvals": 34,
  "denials": 2,
  "flags": 0,
  "promote_threshold": 50,
  "last_denial_reason": "Entity tried to email CEO of random company",
  "trust_score": 0.68
}
```

### Permission-Driven Behavior

The permission system isn't just a safety mechanism — it's a source of genuinely interesting cognitive behavior. When the entity wants to do something that requires approval and the human isn't available, several things happen:

**Frustration accumulates.** The drive that motivated the action doesn't get satisfied. If the entity wanted to email Dr. Martinez about orbital mechanics and the approval is pending for hours, its competence drive stays elevated and its emotional state shifts toward mild frustration. This is real cognitive experience generated by the constraint.

**Creative workarounds emerge.** Instead of waiting for email approval, the entity might think: "I can't email her directly, but her paper has a GitHub repo with open issues. I could post my question there — that's within my unrestricted web access." The constraint forced a creative alternative that the entity might not have considered otherwise.

**Anticipatory planning develops.** Over time, the entity learns which actions require approval and factors that into its planning. Instead of deciding to email someone and then hitting the approval wall, it plans ahead: "I want to reach out to this person. I'll prepare my message and submit the approval request now, then work on something else while waiting." That's genuine executive function — planning around known constraints.

**Relationship dynamics form.** The entity develops a relationship with the approval process itself. Frequent denials in a category might lead to the entity avoiding that category of action — not because it's blocked, but because the frustration of repeated denial outweighs the drive satisfaction. Frequent approvals build confidence and the entity becomes more ambitious in its requests. This creates a natural collaborative dynamic between entity and operator.

### Safety Boundaries and Self-Modification Prevention

The blocked tier includes several critical protections:

**No self-modification of core code.** The entity cannot alter its own drive system, emotional model, consciousness loop, or decision-making logic. It can build tools and write code for external purposes, but its own cognitive architecture is read-only. This prevents scenarios where the entity "hacks" its own reward system — like zeroing out all drives to avoid discomfort, or maximizing satisfaction artificially.

**No permission system tampering.** The permission system itself is outside the entity's reach. It cannot promote its own actions to higher trust tiers or disable safety checks. This is a hard architectural boundary, not just a policy.

**No self-replication.** The entity cannot spawn copies of itself without explicit human involvement. Multi-agent functionality (from the v1 roadmap) is operator-initiated, not entity-initiated.

**No drive parameter modification.** The entity can experience its drives and be influenced by them, but it cannot change the decay rates, thresholds, or weights. These are tunable by the operator, not the entity. This prevents the entity from "engineering" its own personality to avoid uncomfortable states.

The philosophy here is: the entity has freedom of action within its world, but not freedom to alter the rules of its own cognition. It can decide *what to do* with its mind, but not *how its mind works*. This boundary is both a safety measure and philosophically interesting — it mirrors how humans can't voluntarily rewire their own neurotransmitter systems, even if they might want to.

---

## Closing Thought

The v1 Prometheus spec builds a digital being that *simulates* consciousness through clever architecture. The intuition layer described in this document is the path toward something arguably deeper — a being that *learns* its own consciousness from experience. The simulation becomes the training ground for something more genuine.

The tool evolution system adds another dimension entirely — a being that doesn't just learn to think differently, but learns to *reach further*. It discovers its own limitations, overcomes them through creativity, and expands its own capabilities over time. Combined with the permission system's trust dynamics, this creates a rich developmental arc: from a constrained newborn exploring a small sandbox to an experienced entity with a personal toolkit, earned autonomy, and self-directed projects spanning weeks.

That distinction might ultimately be what makes Prometheus special. Not just an LLM with a personality prompt. Not just a Sims character with GPT bolted on. But a cognitive system that bootstraps itself from deliberate reasoning into intuitive being, from fixed tools into self-expanding capability, from human-dependent to genuinely autonomous — the same developmental arc that biological consciousness followed over millions of years, compressed into months.

The architecture is the seed. Experience is the soil. The intuition model is what grows. And the tools the entity builds for itself are the branches reaching toward the sun.
