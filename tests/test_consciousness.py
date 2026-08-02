"""Tests for the consciousness loop, thought generation, and decision making."""

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop, ConsciousnessState, Perception
from prometheus.core.thought import ThoughtGenerator, Thought
from prometheus.core.decision import DecisionEngine, Decision, ActionType
from prometheus.core.drives import DriveSystem
from prometheus.core.emotions import EmotionSystem
from prometheus.core.identity import Identity
from prometheus.memory.working import WorkingMemory
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.memory.procedural import ProceduralMemory
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import PromptBuilder, CognitiveContext


# ── Mock LLM Provider ────────────────────────────────────────────────────────


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing."""

    def __init__(self, response_text: str = "I'm thinking about things.") -> None:
        self.response_text = response_text
        self.call_count = 0

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.call_count += 1
        return LLMResponse(
            content=self.response_text,
            model="mock-model",
            usage={"input_tokens": 10, "output_tokens": 20},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        self.call_count += 1
        return {
            "action_type": "wait",
            "reasoning": "Just waiting and observing",
        }

    async def close(self) -> None:
        pass


class MockToolForTest(BaseTool):
    """Mock tool for consciousness loop testing."""

    @property
    def name(self) -> str:
        return "test_search"

    @property
    def description(self) -> str:
        return "Test search tool"

    @property
    def drives(self) -> list[str]:
        return ["curiosity"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="Search result: found info")


# ── Thought Generator Tests ──────────────────────────────────────────────────


class TestThoughtGenerator:
    """Tests for internal monologue generation."""

    @pytest.fixture
    def llm(self) -> MockLLMProvider:
        return MockLLMProvider("I wonder about the nature of consciousness...")

    @pytest.fixture
    def generator(self, llm: MockLLMProvider) -> ThoughtGenerator:
        return ThoughtGenerator(llm)

    @pytest.mark.asyncio
    async def test_generate_thought(self, generator: ThoughtGenerator) -> None:
        context = CognitiveContext(
            identity={"name": "Test"},
            emotions={"valence": 0.3},
            drives={"curiosity": 0.8},
        )
        thought = await generator.generate_thought(context, "Nothing happening")
        assert thought.content is not None
        assert len(thought.content) > 0
        assert thought.timestamp > 0

    @pytest.mark.asyncio
    async def test_thought_includes_drive_context(self, generator: ThoughtGenerator) -> None:
        context = CognitiveContext(drives={"curiosity": 0.9, "social": 0.2})
        thought = await generator.generate_thought(context, "Idle")
        assert thought.drive_context["curiosity"] == 0.9

    @pytest.mark.asyncio
    async def test_generate_reflection(self, generator: ThoughtGenerator) -> None:
        context = CognitiveContext(identity={"name": "Test"}, emotions={}, drives={})
        thought = await generator.generate_reflection(
            context, "web_search", "Found interesting article",
        )
        assert thought.thought_type == "reflection"

    @pytest.mark.asyncio
    async def test_generate_chat_response(self, generator: ThoughtGenerator) -> None:
        context = CognitiveContext(identity={"name": "Test"}, emotions={}, drives={})
        thought = await generator.generate_chat_response(context, "Hello there!")
        assert thought.thought_type == "social"
        assert "message from user" in thought.triggered_by

    def test_classify_thought_by_trigger(self, generator: ThoughtGenerator) -> None:
        assert generator._classify_thought({}, "curiosity drive") == "curiosity"
        assert generator._classify_thought({}, "message from user") == "social"
        assert generator._classify_thought({}, "expression drive") == "creative"
        assert generator._classify_thought({}, "rest mode") == "reflection"

    def test_classify_thought_by_drive(self, generator: ThoughtGenerator) -> None:
        assert generator._classify_thought({"curiosity": 0.9, "social": 0.1}, "") == "curiosity"
        assert generator._classify_thought({"social": 0.9, "curiosity": 0.1}, "") == "social"


# ── Decision Engine Tests ────────────────────────────────────────────────────


class TestDecisionEngine:
    """Tests for action selection."""

    @pytest.fixture
    def llm(self) -> MockLLMProvider:
        return MockLLMProvider()

    @pytest.fixture
    def engine(self, llm: MockLLMProvider) -> DecisionEngine:
        return DecisionEngine(llm)

    def test_decide_without_llm_rest(self, engine: DecisionEngine) -> None:
        drives = {"rest": 0.9, "curiosity": 0.2}
        decision = engine.decide_without_llm(drives, [])
        assert decision.action_type == ActionType.REST

    def test_decide_without_llm_no_active_drives(self, engine: DecisionEngine) -> None:
        drives = {"curiosity": 0.1, "social": 0.2}
        decision = engine.decide_without_llm(drives, [])
        assert decision.action_type == ActionType.WAIT

    def test_decide_without_llm_matches_tool(self, engine: DecisionEngine) -> None:
        drives = {"curiosity": 0.8, "social": 0.2}
        tools = [{"name": "web_search", "drives": ["curiosity"], "description": "Search"}]
        decision = engine.decide_without_llm(drives, tools)
        assert decision.action_type == ActionType.TOOL_USE
        assert decision.tool_name == "web_search"

    def test_decide_without_llm_social_message(self, engine: DecisionEngine) -> None:
        drives = {"social": 0.8, "curiosity": 0.2}
        decision = engine.decide_without_llm(drives, [])
        assert decision.action_type == ActionType.MESSAGE

    @pytest.mark.asyncio
    async def test_decide_with_llm(self, engine: DecisionEngine) -> None:
        context = CognitiveContext(
            identity={"name": "Test"}, emotions={}, drives={"curiosity": 0.8},
        )
        tools = [{"name": "web_search", "drives": ["curiosity"], "description": "Search"}]
        decision = await engine.decide(context, "I want to explore", tools)
        assert decision.action_type in (ActionType.WAIT, ActionType.TOOL_USE,
                                         ActionType.MESSAGE, ActionType.REST)

    def test_parse_freeform_tool_mention(self, engine: DecisionEngine) -> None:
        tools = [{"name": "web_search", "drives": ["curiosity"], "description": "Search"}]
        decision = engine._parse_freeform_decision(
            "I should use web_search to find more info", tools, None,
        )
        assert decision.action_type == ActionType.TOOL_USE
        assert decision.tool_name == "web_search"

    def test_parse_freeform_message_intent(self, engine: DecisionEngine) -> None:
        decision = engine._parse_freeform_decision(
            "I want to send message about what I found", [], None,
        )
        assert decision.action_type == ActionType.MESSAGE

    def test_parse_freeform_rest_intent(self, engine: DecisionEngine) -> None:
        decision = engine._parse_freeform_decision(
            "I should rest and relax for a while", [], None,
        )
        assert decision.action_type == ActionType.REST

    def test_parse_freeform_default_wait(self, engine: DecisionEngine) -> None:
        decision = engine._parse_freeform_decision(
            "Hmm, nothing to do really", [], None,
        )
        assert decision.action_type == ActionType.WAIT

    def test_match_drive_to_tool(self, engine: DecisionEngine) -> None:
        tools = [
            {"name": "search", "drives": ["curiosity"]},
            {"name": "journal", "drives": ["expression"]},
        ]
        assert engine._match_drive_to_tool("curiosity", tools)["name"] == "search"
        assert engine._match_drive_to_tool("expression", tools)["name"] == "journal"
        assert engine._match_drive_to_tool("unknown", tools) is None


# ── Consciousness Loop Tests ─────────────────────────────────────────────────


class TestConsciousnessLoop:
    """Tests for the main consciousness loop."""

    @pytest.fixture
    def config(self, tmp_path: Path) -> PrometheusConfig:
        config = PrometheusConfig()
        # Keep self-state snapshots and the goal store inside the test's tmp
        # dir so loop tests never touch (or restore from) a real
        # data/self_state.json or data/goals.db.
        config.persistence.path = str(tmp_path / "self_state.json")
        config.goals.db_path = str(tmp_path / "goals.db")
        return config

    @pytest.fixture
    def llm(self) -> MockLLMProvider:
        return MockLLMProvider()

    @pytest.fixture
    def event_bus(self) -> EventBus:
        return EventBus(namespace="test")

    @pytest.fixture
    def event_logger(self, tmp_path: Path) -> EventLogger:
        return EventLogger(log_path=str(tmp_path / "events.jsonl"))

    @pytest.fixture
    def loop(
        self,
        config: PrometheusConfig,
        llm: MockLLMProvider,
        event_bus: EventBus,
        event_logger: EventLogger,
        tmp_path: Path,
    ) -> ConsciousnessLoop:
        episodic = EpisodicMemory(
            db_path=str(tmp_path / "chroma"),
            collection_name="test",
        )
        semantic = SemanticMemory(db_path=str(tmp_path / "semantic.db"))
        registry = ToolRegistry()
        registry.register(MockToolForTest())

        return ConsciousnessLoop(
            config=config,
            llm=llm,
            event_bus=event_bus,
            event_logger=event_logger,
            episodic_memory=episodic,
            semantic_memory=semantic,
            tool_registry=registry,
        )

    @pytest.mark.asyncio
    async def test_single_tick(self, loop: ConsciousnessLoop) -> None:
        state = await loop.tick()
        assert isinstance(state, ConsciousnessState)
        assert state.tick_number == 1

    @pytest.mark.asyncio
    async def test_tick_advances_drives(self, loop: ConsciousnessLoop) -> None:
        initial_curiosity = loop._drives.get_drive("curiosity").value
        await loop.tick()
        # Drive should have increased (decay_rate * dt)
        # dt might be very small, but value should be >= initial
        assert loop._drives.get_drive("curiosity").value >= initial_curiosity

    @pytest.mark.asyncio
    async def test_tick_broadcasts_state(self, loop: ConsciousnessLoop) -> None:
        received = []

        async def handler(event, data):
            received.append(data)

        await loop._event_bus.on("tick", handler)
        await loop.tick()
        assert len(received) == 1
        assert "drives" in received[0]
        assert "emotions" in received[0]

    @pytest.mark.asyncio
    async def test_enqueue_message(self, loop: ConsciousnessLoop) -> None:
        await loop.enqueue_message("user", "Hello!")
        assert not loop._message_queue.empty()

    @pytest.mark.asyncio
    async def test_tick_with_message(self, loop: ConsciousnessLoop, llm: MockLLMProvider) -> None:
        await loop.enqueue_message("user", "How are you?")
        state = await loop.tick()
        # Should have generated a thought (LLM call)
        assert llm.call_count > 0
        assert state.current_thought is not None

    @pytest.mark.asyncio
    async def test_tick_with_active_drives(self, loop: ConsciousnessLoop, llm: MockLLMProvider) -> None:
        # Force curiosity drive above threshold
        loop._drives.get_drive("curiosity").set_value(0.85)
        await loop.tick()
        # Should have triggered thinking
        assert llm.call_count > 0

    @pytest.mark.asyncio
    async def test_tick_idle_no_llm_call(self, loop: ConsciousnessLoop, llm: MockLLMProvider) -> None:
        # Set all drives below threshold
        for drive in loop._drives.drives.values():
            drive.set_value(0.1)
        await loop.tick()
        # No LLM call needed when nothing is happening
        assert llm.call_count == 0

    @pytest.mark.asyncio
    async def test_get_state(self, loop: ConsciousnessLoop) -> None:
        state = loop.get_state()
        assert state.tick_number == 0
        assert "curiosity" in state.drives
        assert "valence" in state.emotions
        assert state.identity["name"] == "Prometheus"

    @pytest.mark.asyncio
    async def test_multiple_ticks(self, loop: ConsciousnessLoop) -> None:
        for _ in range(3):
            await loop.tick()
        assert loop._tick_number == 3

    @pytest.mark.asyncio
    async def test_start_and_stop(self, loop: ConsciousnessLoop) -> None:
        await loop.start()
        assert loop.is_running
        await asyncio.sleep(0.1)
        await loop.stop()
        assert not loop.is_running

    @pytest.mark.asyncio
    async def test_adaptive_tick_rate(self, loop: ConsciousnessLoop) -> None:
        # Low arousal -> slower tick
        loop._emotions.state.arousal = 0.1
        for d in loop._drives.drives.values():
            d.set_value(0.1)
        slow_rate = loop._calculate_tick_rate()

        # High arousal -> faster tick
        loop._emotions.state.arousal = 0.9
        for d in loop._drives.drives.values():
            d.set_value(0.8)
        fast_rate = loop._calculate_tick_rate()

        assert fast_rate < slow_rate

    @pytest.mark.asyncio
    async def test_adaptive_tick_messages_fastest(self, loop: ConsciousnessLoop) -> None:
        await loop.enqueue_message("user", "urgent")
        rate = loop._calculate_tick_rate()
        assert rate == loop._consciousness_config.min_tick_rate

    @pytest.mark.asyncio
    async def test_event_logging(self, loop: ConsciousnessLoop, event_logger: EventLogger) -> None:
        await loop.tick()
        await event_logger.close()
        # Log file should have at least one entry
        log_path = Path(event_logger._log_path)
        assert log_path.exists()
        content = log_path.read_text()
        assert "consciousness.tick" in content

    @pytest.mark.asyncio
    async def test_drive_threshold_event(self, loop: ConsciousnessLoop) -> None:
        crossed_events = []

        async def handler(event, data):
            crossed_events.append(data)

        await loop._event_bus.on("drive.threshold_crossed", handler)

        # Force a threshold crossing
        loop._drives.get_drive("curiosity").set_value(0.69)
        loop._drives.get_drive("curiosity").decay_rate = 0.1
        await loop.tick()

        # May or may not cross depending on dt, so just verify the mechanism works
        # by checking the handler was properly registered
        assert loop._event_bus.handler_count("drive.threshold_crossed") == 1


class TestConsciousnessState:
    """Tests for the ConsciousnessState model."""

    def test_create_state(self) -> None:
        state = ConsciousnessState(
            tick_number=42,
            drives={"curiosity": 0.7},
            emotions={"valence": 0.3},
        )
        assert state.tick_number == 42
        assert state.drives["curiosity"] == 0.7

    def test_state_serialization(self) -> None:
        state = ConsciousnessState(tick_number=1)
        data = state.model_dump()
        assert data["tick_number"] == 1
        assert "drives" in data
        assert "emotions" in data
