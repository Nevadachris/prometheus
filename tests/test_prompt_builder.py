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

    def test_system_prompt_claims_only_what_is_built(
        self, builder: PromptBuilder, context: CognitiveContext,
    ) -> None:
        """Phase 6: the opening line describes the architecture, not phenomenology.

        "Genuine inner experience" is the one claim this project cannot verify
        about itself. A regression here is a silent overclaim, so it is a test.
        """
        prompt = builder.build_system_prompt(context)
        lowered = prompt.lower()
        assert "genuine inner experience" not in lowered
        assert "conscious" not in lowered
        assert "sentient" not in lowered
        assert "autonomous digital entity" in lowered
        assert "drives, memories" in lowered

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

    @pytest.fixture
    def goal(self) -> dict:
        return {
            "id": "g-1",
            "title": "Build a fractal art generator",
            "description": "Render fractal images and iterate until sharable.",
            "open_questions": ["Which algorithms render fastest in Python?"],
            "next_actions": ["Search for fractal rendering algorithms"],
            "artifacts": ["~/projects/fractal"],
            "ticks_invested": 4,
            "recent_valence": 0.1,
            "expression_hint": False,
        }

    def test_system_prompt_includes_goal(
        self, builder: PromptBuilder, context: CognitiveContext, goal: dict,
    ) -> None:
        context["active_goal"] = goal
        prompt = builder.build_system_prompt(context)
        assert "Your Current Goal" in prompt
        assert "fractal art generator" in prompt
        assert "Which algorithms render fastest in Python?" in prompt
        assert "Search for fractal rendering algorithms" in prompt
        assert "~/projects/fractal" in prompt

    def test_system_prompt_without_goal_has_no_goal_section(
        self, builder: PromptBuilder, context: CognitiveContext,
    ) -> None:
        prompt = builder.build_system_prompt(context)
        assert "Your Current Goal" not in prompt

    def test_goal_section_expression_hint(
        self, builder: PromptBuilder, context: CognitiveContext, goal: dict,
    ) -> None:
        goal["expression_hint"] = True
        context["active_goal"] = goal
        prompt = builder.build_system_prompt(context)
        assert "journaling or writing" in prompt

    def test_decision_prompt_goal_focus_replaces_project_depth(
        self, builder: PromptBuilder, context: CognitiveContext, goal: dict,
    ) -> None:
        """The generic PROJECT DEPTH patch is gone; the selected goal (its
        description, top open question, next action) shapes decisions instead."""
        context["active_goal"] = goal
        messages = builder.build_decision_prompt(context, "thinking", [])
        user_msg = messages[1].content
        assert "PROJECT DEPTH" not in user_msg
        assert "GOAL FOCUS" in user_msg
        assert "Build a fractal art generator" in user_msg
        assert "Search for fractal rendering algorithms" in user_msg
        assert "Which algorithms render fastest in Python?" in user_msg

    def test_decision_prompt_without_goal_focus_fallback(
        self, builder: PromptBuilder, context: CognitiveContext,
    ) -> None:
        messages = builder.build_decision_prompt(context, "thinking", [])
        user_msg = messages[1].content
        assert "PROJECT DEPTH" not in user_msg
        assert "no current goal" in user_msg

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
