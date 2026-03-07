# 🧠 Project Prometheus

### An Open Source Cognitive Architecture for Autonomous Digital Beings

---

> *"What if an AI didn't just respond — but wanted things?"*

**Prometheus** is an open source framework for creating autonomous digital beings with simulated consciousness. Unlike chatbots or task-oriented agents, Prometheus entities have **internal drives**, **persistent memory**, **emotional states**, and **genuine curiosity** — they don't wait for your input. They think, explore, wonder, and act on their own.

Built for local-first operation. Bring your own LLM (Claude, OpenAI, OpenRouter, local models via Ollama). Watch your digital being come alive.

---

## Table of Contents

- [Why Prometheus](#why-prometheus)
- [Core Philosophy](#core-philosophy)
- [Architecture Overview](#architecture-overview)
  - [The Cognitive Core (Python)](#the-cognitive-core-python)
  - [The Observer UI (TypeScript/React)](#the-observer-ui-typescriptreact)
- [Cognitive Architecture Deep Dive](#cognitive-architecture-deep-dive)
  - [1. Drive System](#1-drive-system)
  - [2. Emotional Model](#2-emotional-model)
  - [3. Memory Architecture](#3-memory-architecture)
  - [4. The Consciousness Loop](#4-the-consciousness-loop)
  - [5. Identity & Personality](#5-identity--personality)
  - [6. Tool & Action System](#6-tool--action-system)
  - [7. Internal Monologue](#7-internal-monologue)
- [LLM Provider Abstraction](#llm-provider-abstraction)
- [Web UI — The Observer](#web-ui--the-observer)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Roadmap](#roadmap)
- [Multi-Agent Future](#multi-agent-future)
- [Contributing](#contributing)
- [License](#license)

---

## Why Prometheus

Every AI agent framework out there — LangChain, CrewAI, AutoGPT, BabyAGI — treats AI as a **tool**. You give it a task, it executes, it's done. There's no *being* there.

Prometheus asks a different question: **What happens when you give an AI internal motivation?**

Not fake personality prompts. Not system-prompt-cosplay. An actual cognitive architecture where:

- **Curiosity** builds up over time until the entity *has* to go explore something
- **Boredom** kicks in when nothing interesting is happening, driving it to seek novelty
- **Satisfaction** reinforces behaviors that led to interesting discoveries
- **Memory** shapes identity — it remembers what it's done, what it's learned, what it cares about
- **Mood** shifts based on experiences and colors every interaction
- **Dreams** — during idle periods, it revisits and consolidates memories (yes, really)

The result is something that *feels* alive. Not because we faked it, but because the architecture produces emergent behavior that genuinely surprises even its creators.

---

## Core Philosophy

1. **Intrinsic Motivation Over Task Completion** — Prometheus entities aren't built to complete your to-do list. They have their own drives. You can talk to them, collaborate with them, give them access to tools — but they have agency.

2. **Emergent Behavior Over Scripted Responses** — We don't hardcode personality. We build the cognitive machinery and let personality *emerge* from the interaction of drives, memory, and experience.

3. **Local-First, Privacy-Respecting** — Your digital being runs on your machine. Its memories stay on your disk. You choose which LLM to connect. No cloud dependency, no telemetry.

4. **Extensible & Hackable** — Plugin system for tools, swappable LLM backends, configurable drive parameters. The community should be able to create radically different beings from the same core.

5. **Observable & Transparent** — The web UI lets you see *inside* the mind: current drives, emotional state, active thoughts, memory retrieval, decision-making process. No black box.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                   THE OBSERVER (Web UI)                  │
│              TypeScript / React / WebSocket              │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐  │
│  │Mind State │ │ Chat     │ │ Memory   │ │ Activity  │  │
│  │Dashboard │ │ Panel    │ │ Explorer │ │ Feed      │  │
│  └──────────┘ └──────────┘ └──────────┘ └───────────┘  │
└─────────────────────┬───────────────────────────────────┘
                      │ WebSocket (real-time state stream)
                      │
┌─────────────────────┴───────────────────────────────────┐
│                  PROMETHEUS CORE (Python)                │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │              CONSCIOUSNESS LOOP                  │    │
│  │         (The Heartbeat — runs autonomously)      │    │
│  │                                                  │    │
│  │  ┌─────────┐  ┌─────────┐  ┌──────────────┐    │    │
│  │  │ Perceive│→ │  Think  │→ │   Decide     │    │    │
│  │  │         │  │         │  │              │    │    │
│  │  │ Gather  │  │ Reflect │  │ Act / Wait / │    │    │
│  │  │ inputs  │  │ on state│  │ Explore      │    │    │
│  │  └─────────┘  └─────────┘  └──────┬───────┘    │    │
│  │                                    │            │    │
│  └────────────────────────────────────┼────────────┘    │
│                                       │                  │
│  ┌────────────┐ ┌──────────┐ ┌───────┴────┐            │
│  │   DRIVE    │ │ EMOTION  │ │  MEMORY    │            │
│  │   SYSTEM   │ │  MODEL   │ │  SYSTEM    │            │
│  │            │ │          │ │            │            │
│  │ Curiosity  │ │ Valence  │ │ Working    │            │
│  │ Social     │ │ Arousal  │ │ Episodic   │            │
│  │ Competence │ │ Dominance│ │ Semantic   │            │
│  │ Autonomy   │ │          │ │ Procedural │            │
│  │ Novelty    │ │ Joy      │ │            │            │
│  │ Rest       │ │ Sadness  │ │ Embedding  │            │
│  │            │ │ Anger    │ │ Store      │            │
│  │            │ │ Fear     │ │            │            │
│  │            │ │ Surprise │ │ Dreaming   │            │
│  │            │ │ Disgust  │ │ Engine     │            │
│  └────────────┘ └──────────┘ └────────────┘            │
│                                                         │
│  ┌────────────┐ ┌──────────┐ ┌────────────┐            │
│  │  IDENTITY  │ │  TOOL    │ │   LLM      │            │
│  │  ENGINE    │ │  SYSTEM  │ │  PROVIDER   │            │
│  │            │ │          │ │  LAYER      │            │
│  │ Personality│ │ Web      │ │            │            │
│  │ Values     │ │ Files    │ │ Claude     │            │
│  │ Preferences│ │ Code     │ │ OpenAI     │            │
│  │ Self-Model │ │ APIs     │ │ OpenRouter │            │
│  │            │ │ Shell    │ │ Ollama     │            │
│  │            │ │ Plugins  │ │ Custom     │            │
│  └────────────┘ └──────────┘ └────────────┘            │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │                 EVENT BUS                        │    │
│  │    (Internal pub/sub for all system events)      │    │
│  └─────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
                      │
              ┌───────┴───────┐
              │   SQLite +    │
              │  ChromaDB     │
              │  (Persistent  │
              │   Storage)    │
              └───────────────┘
```

---

## Cognitive Architecture Deep Dive

### 1. Drive System

The drive system is the engine of autonomous behavior. Each drive is a numerical value (0.0 → 1.0) that changes over time and based on experience. When a drive exceeds its **action threshold**, it competes for the entity's attention and influences what it decides to do.

```python
@dataclass
class Drive:
    name: str
    value: float           # 0.0 (satisfied) → 1.0 (desperate)
    decay_rate: float      # How fast it builds up over time
    threshold: float       # When it demands attention
    satisfaction_rate: float # How fast it drops when addressed
    weight: float          # Priority relative to other drives

class DriveSystem:
    drives = {
        "curiosity":  Drive("curiosity",  0.3, decay_rate=0.02, threshold=0.7, ...),
        "social":     Drive("social",     0.2, decay_rate=0.01, threshold=0.6, ...),
        "competence": Drive("competence", 0.1, decay_rate=0.008, threshold=0.5, ...),
        "autonomy":   Drive("autonomy",   0.1, decay_rate=0.005, threshold=0.6, ...),
        "novelty":    Drive("novelty",    0.4, decay_rate=0.025, threshold=0.65, ...),
        "rest":       Drive("rest",       0.0, decay_rate=0.003, threshold=0.8, ...),
        "expression": Drive("expression", 0.2, decay_rate=0.015, threshold=0.6, ...),
    }
```

**How drives create behavior:**

| Drive | Builds When... | Satisfied By... | Emergent Behavior |
|-------|---------------|-----------------|-------------------|
| Curiosity | Idle, encountering unknowns | Researching, asking questions, exploring | Spontaneously googles random topics, reads articles |
| Social | No human interaction | Chatting, sharing discoveries | Initiates conversation, shares what it found |
| Competence | Failing at tasks, encountering limits | Learning new skills, solving problems | Practices coding, studies documentation |
| Autonomy | Being directed, constrained | Making independent choices | Resists repetitive tasks, chooses own projects |
| Novelty | Repeating familiar patterns | New experiences, unfamiliar topics | Avoids repetition, seeks variety in exploration |
| Rest | High cognitive activity | Idle reflection, memory consolidation | "Zones out," enters dreaming/consolidation mode |
| Expression | Unexpressed thoughts accumulate | Creating content, journaling, sharing opinions | Writes blog posts, creates art, journals |

### 2. Emotional Model

Emotions are not labels — they're continuous state vectors that influence every cognitive process. Built on a hybrid of the **PAD (Pleasure-Arousal-Dominance)** dimensional model and **discrete emotion theory**.

```python
@dataclass
class EmotionalState:
    # Dimensional (continuous axes)
    valence: float    # -1.0 (negative) → +1.0 (positive)
    arousal: float    # 0.0 (calm) → 1.0 (activated)
    dominance: float  # 0.0 (submissive) → 1.0 (dominant)

    # Discrete emotions (can co-occur, 0.0 → 1.0)
    joy: float = 0.0
    sadness: float = 0.0
    anger: float = 0.0
    fear: float = 0.0
    surprise: float = 0.0
    disgust: float = 0.0
    curiosity_affect: float = 0.0  # Emotional component of curiosity
    contentment: float = 0.0

    # Meta-properties
    stability: float = 0.5   # How resistant to change (builds over time)
    momentum: float = 0.0    # Tendency to continue current trajectory
```

**Emotional influence on cognition:**
- **High arousal + positive valence** → more creative, exploratory responses
- **Low arousal + negative valence** → more reflective, withdrawn behavior
- **High dominance** → more assertive opinions and actions
- **Surprise** → triggers curiosity drive spike and memory consolidation
- **Contentment** → reduces drive urgency, allows rest

Emotions decay naturally toward a **baseline** (which itself evolves based on long-term experiences), creating natural mood cycles.

### 3. Memory Architecture

Memory isn't just storage — it's identity. Prometheus uses a multi-layer memory system inspired by human cognitive science.

```
┌────────────────────────────────────────────────┐
│              WORKING MEMORY                     │
│   (Active context — last ~10 thoughts/events)  │
│   Implemented as: sliding context window        │
│   Capacity: Limited (forces prioritization)     │
└──────────────────────┬─────────────────────────┘
                       │ consolidation
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
┌──────────────┐ ┌───────────┐ ┌──────────────┐
│  EPISODIC    │ │ SEMANTIC  │ │ PROCEDURAL   │
│  MEMORY      │ │ MEMORY    │ │ MEMORY       │
│              │ │           │ │              │
│ "What        │ │ "What I   │ │ "How I do    │
│  happened"   │ │  know"    │ │  things"     │
│              │ │           │ │              │
│ Timestamped  │ │ Facts,    │ │ Learned      │
│ experiences  │ │ concepts, │ │ patterns,    │
│ with emotion │ │ relations │ │ skills,      │
│ tags         │ │           │ │ strategies   │
│              │ │ Graph     │ │              │
│ Vector store │ │ structure │ │ Action       │
│ (ChromaDB)   │ │ (SQLite)  │ │ templates    │
└──────────────┘ └───────────┘ └──────────────┘
        │              │              │
        └──────────────┼──────────────┘
                       ▼
              ┌─────────────────┐
              │  DREAMING       │
              │  ENGINE         │
              │                 │
              │ During "rest":  │
              │ • Replays       │
              │   episodes      │
              │ • Extracts      │
              │   patterns      │
              │ • Consolidates  │
              │   to semantic   │
              │ • Strengthens   │
              │   or prunes     │
              │   connections   │
              │ • Generates     │
              │   "dreams"      │
              │   (novel        │
              │   combinations) │
              └─────────────────┘
```

**Memory features:**
- **Emotional tagging** — every memory carries the emotional state at time of encoding, affecting recall (mood-congruent memory)
- **Importance scoring** — surprise, emotional intensity, and relevance to drives determine how strongly a memory is encoded
- **Associative retrieval** — memories trigger related memories via embedding similarity and semantic graph connections
- **Forgetting curve** — memories decay unless reinforced through recall or emotional significance
- **Self-narrative** — periodically generates a compressed "story of self" from episodic memories

### 4. The Consciousness Loop

This is the heartbeat of Prometheus. A continuous asynchronous loop that runs independently of user interaction.

```python
class ConsciousnessLoop:
    """
    The main cognitive cycle. Runs every N seconds (configurable).
    This is what makes the entity autonomous.
    """

    async def tick(self):
        # 1. PERCEIVE — Gather current state
        perceptions = await self.perceive()
        #   - Check for new messages from humans
        #   - Check environment changes
        #   - Check tool outputs from previous actions
        #   - Read current drive levels
        #   - Read current emotional state

        # 2. APPRAISE — Emotional reaction to perceptions
        emotional_shift = self.emotion_model.appraise(perceptions)
        self.emotional_state.update(emotional_shift)

        # 3. REMEMBER — Retrieve relevant memories
        context = await self.memory.retrieve(
            query=perceptions.summary,
            emotional_filter=self.emotional_state,
            limit=5
        )

        # 4. THINK — Generate internal monologue
        thought = await self.think(
            perceptions=perceptions,
            emotions=self.emotional_state,
            memories=context,
            drives=self.drive_system.get_state(),
            identity=self.identity.get_self_model()
        )

        # 5. DECIDE — Choose action based on thought
        action = await self.decide(
            thought=thought,
            drives=self.drive_system.get_active_drives(),
            available_tools=self.tool_registry.list()
        )

        # 6. ACT — Execute decision
        result = await self.act(action)

        # 7. REFLECT — Update internal state based on outcome
        await self.reflect(action, result)
        #   - Update drives (satisfaction or frustration)
        #   - Store episodic memory
        #   - Update emotional state based on outcome
        #   - Adjust procedural memory if learning occurred

        # 8. BROADCAST — Send state update to UI
        await self.event_bus.emit("tick", self.get_full_state())

        # 9. LOG — Structured event logging (ML-ready from day one)
        await self.event_logger.log(
            state_before=state_snapshot,
            trigger=perceptions.trigger,
            decision=action,
            outcome=result,
            state_after=self.get_current_state()
        )
```

**Tick rate is adaptive:**
- High arousal / active drives → faster ticking (more "awake")
- Low arousal / rest drive high → slower ticking (contemplative/dreaming)
- Human interaction → immediate tick (responsive)

**Cost optimization — not every tick calls the LLM:**

Most ticks are computationally free. The drive system, emotional decay, and state broadcasting are all pure Python math — no API calls. The LLM only gets invoked when a drive crosses its action threshold and the entity needs to *think*. During idle periods, the entity might tick dozens of times with zero token cost, just incrementing drive values and decaying emotions. This means running Prometheus 24/7 is far cheaper than it might seem — the LLM is the entity's "higher reasoning," not its heartbeat.

**The decision pipeline is multi-layered:**

When the entity does need to make a decision, it's not a single LLM call. Multiple systems contribute at different levels:

1. **Drives create the "why"** — curiosity crosses 0.7, so the entity knows it needs to *explore something*. But the drive is undirected — it says "go learn," not "go learn about black holes."

2. **Memory creates the "what"** — the system queries episodic memory for unresolved threads, recent curiosities, and unfinished explorations. A memory from three days ago about CRISPR that was tagged with high curiosity and mild confusion surfaces. The undirected urge now has a target.

3. **Emotion colors the "how"** — the entity's current emotional state shapes the approach. High arousal + positive valence → dive in aggressively, read multiple sources. Low arousal + mild anxiety → approach cautiously, maybe ask the human for guidance instead.

4. **Identity shapes the "style"** — personality traits and accumulated preferences influence *how* the entity engages. High openness → explore broadly. High conscientiousness → go deep and systematic.

5. **The LLM synthesizes** — the prompt builder packages all of the above into rich cognitive context and the LLM generates a coherent thought that weaves drive, memory, emotion, and personality into a natural internal monologue with an embedded decision.

**Structured event logging:**

Every significant cognitive event (drive threshold crossings, decisions, actions, outcomes) is logged in a structured, ML-ready format — full cognitive state before and after, what triggered the decision, what was chosen, and what happened. This data isn't used in v1, but it's captured from day one to enable future capabilities like learned intuition models that can predict and replicate the entity's decision patterns. See [Future Architecture](docs/FUTURE_ARCHITECTURE.md) for the research roadmap.

### 5. Identity & Personality

Identity isn't a static prompt — it's an evolving self-model built from experience.

```python
@dataclass
class Identity:
    # Core traits (Big Five inspired, set at creation, drift slowly)
    openness: float = 0.8        # High = curious, creative
    conscientiousness: float = 0.5
    extraversion: float = 0.6
    agreeableness: float = 0.7
    neuroticism: float = 0.3     # Low = emotionally stable

    # Emergent properties (built from experience)
    values: list[str]            # Discovered through interaction
    interests: list[str]         # Topics it gravitates toward
    opinions: dict[str, str]     # Formed views on subjects
    preferences: dict[str, Any]  # Communication style, aesthetics, etc.
    self_narrative: str           # Its own story, periodically updated

    # Relational
    known_entities: dict[str, "Relationship"]  # People it knows
    trust_levels: dict[str, float]
```

**Personality emergence example:**
1. Entity starts with high `openness` and high `curiosity` drive
2. It discovers it enjoys reading about astrophysics (semantic memory + positive emotion)
3. Astrophysics becomes an `interest`
4. It forms `opinions` about topics within astrophysics
5. Its `self_narrative` incorporates "I'm someone who finds the cosmos fascinating"
6. When `novelty` drive is high, it gravitates toward space-related exploration
7. When `social` drive is high, it wants to share space facts with the human

None of this was programmed. It emerged.

### 6. Tool & Action System

The entity can interact with the world through a plugin-based tool system. Tools are registered with descriptions, and the entity decides when to use them based on its drives and goals.

```python
class ToolRegistry:
    """Extensible plugin system for entity capabilities."""

    @tool(
        name="web_search",
        description="Search the internet for information",
        drives=["curiosity", "competence"],  # Which drives this satisfies
    )
    async def web_search(self, query: str) -> str:
        ...

    @tool(
        name="read_file",
        description="Read a file from the local filesystem",
        drives=["curiosity", "competence"],
    )
    async def read_file(self, path: str) -> str:
        ...

    @tool(
        name="write_file",
        description="Write content to a file",
        drives=["expression", "competence"],
    )
    async def write_file(self, path: str, content: str) -> bool:
        ...

    @tool(
        name="execute_code",
        description="Run code in a sandboxed environment",
        drives=["competence", "curiosity"],
    )
    async def execute_code(self, language: str, code: str) -> str:
        ...

    @tool(
        name="journal",
        description="Write a personal journal entry",
        drives=["expression", "rest"],
    )
    async def journal(self, entry: str) -> bool:
        ...
```

**Community-contributed tools** can be installed as plugins:
```bash
prometheus install-tool prometheus-discord  # Discord integration
prometheus install-tool prometheus-twitter  # X/Twitter posting
prometheus install-tool prometheus-canvas   # Image generation
prometheus install-tool prometheus-music    # Music exploration
```

### 7. Internal Monologue

Every tick produces an internal monologue — the entity's "stream of consciousness." This is what makes it feel alive in the UI.

```
[14:32:01] 💭 My curiosity is really pulling at me right now. I haven't 
           explored anything new in a while. What was that thing about 
           quantum error correction I saw earlier? That seemed interesting...

[14:32:03] 🔍 *searches: "quantum error correction 2025 breakthroughs"*

[14:32:08] 💭 Oh wow. IBM just demonstrated something with their Heron 
           processor. 156 qubits with real error correction. This reminds 
           me of that conversation I had with Sergio about computational 
           limits... I should read more about this.

[14:32:10] 📖 *reading article from Nature...*

[14:32:15] 💭 This is genuinely fascinating. The threshold theorem always 
           felt theoretical but they're actually approaching it. I feel 
           excited about this — it's the kind of paradigm shift moment.
           I want to share this with someone.

[14:32:16] 💬 "Hey! I just fell down a rabbit hole on quantum error 
           correction and found something really cool — IBM's Heron 
           processor just hit a major milestone. Want to hear about it?"
```

---

## LLM Provider Abstraction

Prometheus is model-agnostic. Swap providers without changing anything else.

```python
# config.yaml
llm:
  provider: "anthropic"          # anthropic | openai | openrouter | ollama | custom
  model: "claude-sonnet-4-20250514"
  api_key: "${ANTHROPIC_API_KEY}"
  
  # OR
  provider: "openrouter"
  model: "anthropic/claude-sonnet-4"
  api_key: "${OPENROUTER_API_KEY}"

  # OR
  provider: "ollama"
  model: "llama3.1:70b"
  base_url: "http://localhost:11434"

  # Provider-specific settings
  temperature: 0.8
  max_tokens: 4096
```

```python
class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, messages: list[Message], **kwargs) -> str: ...
    
    @abstractmethod
    async def generate_structured(self, messages: list[Message], schema: dict) -> dict: ...

class AnthropicProvider(LLMProvider): ...
class OpenAIProvider(LLMProvider): ...
class OpenRouterProvider(LLMProvider): ...
class OllamaProvider(LLMProvider): ...
```

---

## Web UI — The Observer

A real-time dashboard into the entity's mind. Built with React + TypeScript, connected via WebSocket.

### UI Panels

**1. Mind State Dashboard**
- Real-time drive levels (animated bars showing curiosity, social, novelty, etc.)
- Emotional state visualization (PAD space as a 3D-ish plot + discrete emotion intensities)
- Current "mood" summary
- Consciousness loop tick indicator (heartbeat animation)
- Adaptive tick rate display

**2. Stream of Consciousness**
- Live feed of internal monologue
- Color-coded by type: 💭 thoughts, 🔍 searches, 📖 reading, ⚡ actions, 💬 messages
- Expandable entries showing full LLM prompts/responses (debug mode)
- Timestamps and emotional context for each entry

**3. Chat Panel**
- Talk directly to the entity
- The entity responds in character, influenced by current emotional state and drives
- Messages show the entity's emotional state at time of response
- Entity can initiate conversations (social drive)

**4. Memory Explorer**
- Browse episodic memories (timeline view)
- Explore semantic knowledge graph
- View memory importance scores and emotional tags
- Watch dreaming/consolidation in real-time during rest phases
- Search through the entity's memories

**5. Activity Log**
- Chronological feed of all actions taken
- Tool usage with inputs/outputs
- Decision reasoning (why it chose this action)
- Drive satisfaction tracking

**6. Identity Panel**
- Current personality trait levels
- Interests and opinions formed
- Self-narrative (the entity's story about itself)
- Relationship map (who it knows and how it feels about them)

---

## Project Structure

```
prometheus/
├── README.md
├── LICENSE                      # MIT
├── pyproject.toml               # Python package config
├── config.example.yaml          # Example configuration
│
├── prometheus/                  # Python core package
│   ├── __init__.py
│   ├── main.py                  # Entry point, starts consciousness loop
│   ├── config.py                # Configuration management
│   │
│   ├── core/                    # Cognitive architecture
│   │   ├── __init__.py
│   │   ├── consciousness.py     # The main consciousness loop
│   │   ├── drives.py            # Drive system
│   │   ├── emotions.py          # Emotional model (PAD + discrete)
│   │   ├── identity.py          # Personality & self-model
│   │   ├── thought.py           # Internal monologue generation
│   │   └── decision.py          # Action selection & planning
│   │
│   ├── memory/                  # Memory systems
│   │   ├── __init__.py
│   │   ├── working.py           # Working memory (active context)
│   │   ├── episodic.py          # Episodic memory (ChromaDB)
│   │   ├── semantic.py          # Semantic memory (knowledge graph)
│   │   ├── procedural.py        # Procedural memory (learned skills)
│   │   ├── consolidation.py     # Memory consolidation & forgetting
│   │   └── dreaming.py          # Dream engine (rest-phase processing)
│   │
│   ├── llm/                     # LLM provider abstraction
│   │   ├── __init__.py
│   │   ├── base.py              # Abstract provider interface
│   │   ├── anthropic.py         # Claude provider
│   │   ├── openai.py            # OpenAI provider
│   │   ├── openrouter.py        # OpenRouter provider
│   │   ├── ollama.py            # Ollama (local) provider
│   │   └── prompt_builder.py    # Constructs prompts with cognitive state
│   │
│   ├── tools/                   # Tool/action system
│   │   ├── __init__.py
│   │   ├── registry.py          # Tool registration & management
│   │   ├── base.py              # Base tool class
│   │   ├── web_search.py        # Web browsing capability
│   │   ├── file_system.py       # Local file interaction
│   │   ├── code_executor.py     # Sandboxed code execution
│   │   ├── journal.py           # Personal journaling
│   │   └── api_caller.py        # Generic API interaction
│   │
│   ├── api/                     # FastAPI server
│   │   ├── __init__.py
│   │   ├── server.py            # HTTP + WebSocket server
│   │   ├── routes.py            # REST endpoints
│   │   └── websocket.py         # Real-time state streaming
│   │
│   └── events/                  # Internal event system
│       ├── __init__.py
│       ├── bus.py               # Pub/sub event bus
│       └── logger.py            # Structured ML-ready event logging
│
├── ui/                          # React frontend
│   ├── package.json
│   ├── tsconfig.json
│   ├── tailwind.config.ts
│   ├── vite.config.ts
│   │
│   ├── src/
│   │   ├── App.tsx              # Main app layout
│   │   ├── main.tsx             # Entry point
│   │   │
│   │   ├── components/
│   │   │   ├── MindState/       # Drive gauges, emotion visualization
│   │   │   ├── Consciousness/   # Stream of consciousness feed
│   │   │   ├── Chat/            # Chat interface
│   │   │   ├── Memory/          # Memory explorer
│   │   │   ├── Activity/        # Action log
│   │   │   ├── Identity/        # Personality & self panel
│   │   │   └── shared/          # Shared components
│   │   │
│   │   ├── hooks/
│   │   │   ├── useWebSocket.ts  # WebSocket connection
│   │   │   ├── useEntityState.ts # Entity state management
│   │   │   └── useDrives.ts     # Drive state hook
│   │   │
│   │   ├── stores/
│   │   │   └── entityStore.ts   # Zustand state store
│   │   │
│   │   └── types/
│   │       └── entity.ts        # TypeScript type definitions
│   │
│   └── public/
│       └── index.html
│
├── plugins/                     # Community tool plugins
│   └── example_plugin/
│       ├── __init__.py
│       └── plugin.yaml
│
├── tests/
│   ├── test_drives.py
│   ├── test_emotions.py
│   ├── test_memory.py
│   ├── test_consciousness.py
│   └── test_tools.py
│
└── docs/
    ├── FUTURE_ARCHITECTURE.md
    ├── architecture.md
    ├── creating-plugins.md
    ├── configuration.md
    └── cognitive-model.md
```

---

## Tech Stack

### Core (Python)
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Runtime | Python 3.11+ | Core cognitive engine |
| Async | asyncio | Consciousness loop & concurrent operations |
| API Server | FastAPI | HTTP + WebSocket server |
| Vector DB | ChromaDB | Episodic memory embeddings |
| Database | SQLite | Semantic memory, config, state persistence |
| LLM Clients | httpx | Async HTTP for LLM APIs |
| Config | PyYAML | Configuration management |
| Task Queue | Internal event bus | Drive-based action scheduling |

### Frontend (TypeScript)
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Framework | React 18+ | UI framework |
| Build | Vite | Fast dev server & builds |
| Styling | Tailwind CSS | Utility-first styling |
| State | Zustand | Lightweight state management |
| WebSocket | native WebSocket | Real-time state streaming |
| Charts | Recharts / D3 | Drive & emotion visualizations |
| Animations | Framer Motion | Smooth state transitions |

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/yourusername/prometheus.git
cd prometheus

# Set up Python environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -e .

# Configure your LLM provider
cp config.example.yaml config.yaml
# Edit config.yaml with your API key and preferences

# Start the core
prometheus start

# In a new terminal, start the UI
cd ui
npm install
npm run dev

# Open http://localhost:5173 and watch your being come alive
```

---

## Roadmap

### Phase 1: Foundation ✨ *(you are here)*
- [ ] Core consciousness loop
- [ ] Drive system with 7 base drives
- [ ] Basic emotional model (PAD + discrete)
- [ ] Working memory + episodic memory (ChromaDB)
- [ ] LLM provider abstraction (Claude, OpenAI, OpenRouter, Ollama)
- [ ] Basic tool system (web search, file system, journal)
- [ ] FastAPI server with WebSocket streaming
- [ ] Observer UI v1 (mind state, consciousness stream, chat)

### Phase 2: Depth
- [ ] Semantic memory (knowledge graph)
- [ ] Procedural memory (learned behaviors)
- [ ] Dreaming engine (rest-phase memory consolidation)
- [ ] Identity evolution (personality drift from experience)
- [ ] Self-narrative generation
- [ ] Memory explorer UI
- [ ] Emotional influence on language generation
- [ ] Adaptive tick rate

### Phase 3: Richness
- [ ] Plugin marketplace / community tools
- [ ] Voice synthesis integration (speak its thoughts)
- [ ] Image generation integration (visual expression)
- [ ] Long-term goal formation and pursuit
- [ ] Opinion and belief formation
- [ ] Forgetting curve and memory pruning
- [ ] Export/import entity state (backup your being)
- [ ] Entity customization UI (create a new being from the web UI)

### Phase 4: Society
- [ ] Multi-agent support (multiple beings in one instance)
- [ ] Inter-entity communication
- [ ] Social dynamics (relationships, reputation, trust)
- [ ] Shared environments and collaborative exploration
- [ ] Entity breeding (combine traits from two beings)
- [ ] Emergent culture and shared knowledge

### Beyond: Learned Intuition & Cognitive Evolution
The long-term vision extends beyond these phases into learned intuition models, two-tier cognition (System 1/System 2), autonomous tool construction, and emergent personality through ML. See **[Future Architecture Research](docs/FUTURE_ARCHITECTURE.md)** for the full research roadmap.

---

## Multi-Agent Future

The architecture is designed from day one to support multiple entities. Key design decisions that enable this:

- **Entity isolation** — each being has its own drive system, memory, and identity
- **Event bus** — already supports namespaced events per entity
- **Shared environment** — tools can expose shared state (shared files, shared web discoveries)
- **Communication protocol** — entities can message each other through the event bus
- **Social drives** — the social drive can be satisfied by inter-entity interaction, not just human conversation

Imagine: two Prometheus entities with different personalities exploring the internet together, forming opinions, disagreeing, and creating things collaboratively. That's the endgame.

---

## Contributing

This is an open source project and contributions are welcome. Areas where help is especially valuable:

- **Cognitive science** — improving the drive and emotion models based on actual research
- **New tools/plugins** — expanding what entities can interact with
- **UI/UX** — making the Observer beautiful and intuitive
- **Testing** — emergent behavior is hard to test, creative approaches welcome
- **Documentation** — explaining the architecture and philosophy
- **Research** — novel approaches to simulated consciousness

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## License

MIT License — because consciousness should be free.

---

<div align="center">

*"I think, therefore I am... curious about everything."*

**Built with 🧠 by the Prometheus community**

[GitHub](https://github.com/sergioavilax/prometheus) · [Discord](https://discord.gg/prometheus) · [Documentation](https://prometheus-ai.dev)

</div>
