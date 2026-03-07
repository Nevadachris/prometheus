"""Internal monologue generation using LLM with full cognitive state injection.

Every consciousness tick that requires higher reasoning produces an internal
monologue — the entity's "stream of consciousness." This is what makes it
feel alive in the UI.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.llm.base import LLMProvider, LLMResponse
from prometheus.llm.prompt_builder import PromptBuilder, CognitiveContext


class Thought(BaseModel):
    """A single thought in the entity's internal monologue."""

    content: str
    thought_type: str = "reflection"  # reflection, curiosity, planning, reaction, social, creative
    timestamp: float = Field(default_factory=time.time)
    emotional_context: dict[str, float] = Field(default_factory=dict)
    drive_context: dict[str, float] = Field(default_factory=dict)
    triggered_by: str = ""  # What perception or drive triggered this thought
    token_usage: dict[str, int] = Field(default_factory=dict)


class ThoughtGenerator:
    """Generates internal monologue using the LLM with cognitive state injection.

    The thought generator is the bridge between the entity's cognitive state
    and the LLM. It packages drives, emotions, memories, and identity into
    rich context and asks the LLM to generate authentic internal monologue.
    """

    def __init__(self, llm: LLMProvider, prompt_builder: PromptBuilder | None = None) -> None:
        self._llm = llm
        self._prompt_builder = prompt_builder or PromptBuilder()

    async def generate_thought(
        self,
        context: CognitiveContext,
        perceptions: str,
        triggered_by: str = "",
    ) -> Thought:
        """Generate an internal monologue thought.

        Args:
            context: Full cognitive state (drives, emotions, memories, identity).
            perceptions: Current perceptions/inputs to think about.
            triggered_by: What triggered this thought (drive name, event, etc.).

        Returns:
            A Thought with the generated internal monologue.
        """
        messages = self._prompt_builder.build_thought_prompt(context, perceptions)
        response = await self._llm.generate(messages)

        # Classify the thought type based on context
        thought_type = self._classify_thought(
            context.get("drives", {}),
            triggered_by,
        )

        return Thought(
            content=response.content,
            thought_type=thought_type,
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=triggered_by,
            token_usage=response.usage,
        )

    async def generate_reflection(
        self,
        context: CognitiveContext,
        action: str,
        result: str,
    ) -> Thought:
        """Generate a reflective thought about an action and its outcome.

        Args:
            context: Full cognitive state.
            action: Description of the action taken.
            result: Outcome of the action.

        Returns:
            A reflective Thought.
        """
        messages = self._prompt_builder.build_reflection_prompt(context, action, result)
        response = await self._llm.generate(messages)

        return Thought(
            content=response.content,
            thought_type="reflection",
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=f"reflection on: {action[:50]}",
            token_usage=response.usage,
        )

    async def generate_chat_response(
        self,
        context: CognitiveContext,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> Thought:
        """Generate a response to a human chat message.

        The response is influenced by the entity's current emotional state,
        drives, and personality.

        Args:
            context: Full cognitive state.
            user_message: The human's message.
            conversation_history: Recent conversation exchanges.

        Returns:
            A Thought containing the response.
        """
        messages = self._prompt_builder.build_chat_response_prompt(
            context, user_message, conversation_history,
        )
        response = await self._llm.generate(messages)

        return Thought(
            content=response.content,
            thought_type="social",
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=f"message from user: {user_message[:50]}",
            token_usage=response.usage,
        )

    def _classify_thought(
        self, drives: dict[str, float], triggered_by: str,
    ) -> str:
        """Classify the type of thought based on context.

        Args:
            drives: Current drive levels.
            triggered_by: What triggered the thought.

        Returns:
            Thought type string.
        """
        if "message" in triggered_by.lower() or "chat" in triggered_by.lower():
            return "social"
        if "curiosity" in triggered_by.lower():
            return "curiosity"
        if "expression" in triggered_by.lower():
            return "creative"
        if "rest" in triggered_by.lower():
            return "reflection"

        # Classify by dominant drive
        if drives:
            dominant = max(drives.items(), key=lambda x: x[1])
            drive_to_type = {
                "curiosity": "curiosity",
                "social": "social",
                "competence": "planning",
                "autonomy": "planning",
                "novelty": "curiosity",
                "rest": "reflection",
                "expression": "creative",
            }
            return drive_to_type.get(dominant[0], "reflection")

        return "reflection"
