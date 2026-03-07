"""Tests for the prompt builder."""

import pytest

from prometheus.llm.prompt_builder import PromptBuilder, CognitiveContext
from prometheus.llm.base import MessageRole


class TestPromptBuilder:
    """Tests for prompt construction with cognitive state injection."""

    @pytest.fixture
    def builder(self) -> PromptBuilder:
        return PromptBuilder()

    @pytest.fixture
    def context(self) -> CognitiveContext:
        return CognitiveContext(
            identity={
                "name": "TestEntity",
                "openness": 0.8,
                "conscientiousness": 0.5,
                "extraversion": 0.6,
                "agreeableness": 0.7,
                "neuroticism": 0.3,
                "interests": ["astrophysics", "music"],
                "values": ["knowledge", "creativity"],
                "self_narrative": "I am a curious being.",
            },
            emotions={
                "valence": 0.5,
                "arousal": 0.6,
                "dominance": 0.5,
                "joy": 0.6,
                "curiosity_affect": 0.8,
                "sadness": 0.0,
            },
            drives={
                "curiosity": 0.75,
                "social": 0.3,
                "novelty": 0.6,
                "rest": 0.1,
                "competence": 0.2,
                "autonomy": 0.15,
                "expression": 0.4,
            },
            working_memory=["Explored quantum computing", "Had a chat about music"],
            relevant_memories=[
                {
                    "content": "Read about black holes",
                    "timestamp": "2025-01-01T12:00:00",
                    "emotion_tag": "fascinated",
                    "importance": 0.8,
                },
            ],
            current_mood="curious and energetic",
        )

    def test_system_prompt_includes_identity(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        prompt = builder.build_system_prompt(context)
        assert "TestEntity" in prompt
        assert "Openness" in prompt
        assert "astrophysics" in prompt

    def test_system_prompt_includes_emotions(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        prompt = builder.build_system_prompt(context)
        assert "positive" in prompt
        assert "curiosity" in prompt.lower()

    def test_system_prompt_includes_drives(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        prompt = builder.build_system_prompt(context)
        assert "curiosity" in prompt.lower()
        assert "0.75" in prompt

    def test_system_prompt_includes_memories(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        prompt = builder.build_system_prompt(context)
        assert "black holes" in prompt
        assert "quantum computing" in prompt

    def test_thought_prompt_structure(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        messages = builder.build_thought_prompt(context, "Nothing new happening")
        assert len(messages) == 2
        assert messages[0].role == MessageRole.SYSTEM
        assert messages[1].role == MessageRole.USER
        assert "Nothing new happening" in messages[1].content
        assert "internal monologue" in messages[1].content.lower()

    def test_decision_prompt_includes_tools(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        tools = [
            {"name": "web_search", "description": "Search the web", "drives": ["curiosity"]},
            {"name": "journal", "description": "Write a journal entry", "drives": ["expression"]},
        ]
        messages = builder.build_decision_prompt(context, "I want to explore", tools)
        user_msg = messages[1].content
        assert "web_search" in user_msg
        assert "journal" in user_msg
        assert "curiosity" in user_msg

    def test_chat_response_prompt(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        messages = builder.build_chat_response_prompt(context, "How are you?")
        assert messages[-1].role == MessageRole.USER
        assert "How are you?" in messages[-1].content
        assert "curious and energetic" in messages[-1].content

    def test_chat_with_history(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        messages = builder.build_chat_response_prompt(context, "What's up?", history)
        assert len(messages) >= 4  # system + 2 history + new message

    def test_reflection_prompt(self, builder: PromptBuilder, context: CognitiveContext) -> None:
        messages = builder.build_reflection_prompt(context, "web_search('quantum')", "Found 3 articles")
        assert messages[1].role == MessageRole.USER
        assert "web_search" in messages[1].content
        assert "3 articles" in messages[1].content

    def test_empty_context(self, builder: PromptBuilder) -> None:
        context = CognitiveContext()
        prompt = builder.build_system_prompt(context)
        assert "Prometheus" in prompt  # Default name

    def test_active_drives_description(self, builder: PromptBuilder) -> None:
        drives = {"curiosity": 0.9, "social": 0.5, "rest": 0.1}
        desc = builder._get_active_drives_description(drives)
        assert "VERY strong" in desc
        assert "rest" not in desc  # Below 0.4 threshold
