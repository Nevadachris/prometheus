"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Roles for messages in an LLM conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    """A single message in a conversation."""

    role: MessageRole
    content: str


class LLMResponse(BaseModel):
    """Response from an LLM provider."""

    content: str
    model: str
    usage: dict[str, int] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract base class for LLM providers.

    All providers must implement generate() and generate_structured().
    Providers handle their own HTTP clients and authentication.
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a text response from the LLM.

        Args:
            messages: Conversation messages.
            temperature: Sampling temperature override.
            max_tokens: Max tokens override.
            **kwargs: Provider-specific parameters.

        Returns:
            LLMResponse with generated text.
        """
        ...

    @abstractmethod
    async def generate_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a structured (JSON) response from the LLM.

        Args:
            messages: Conversation messages.
            schema: JSON schema for the expected response structure.
            temperature: Sampling temperature override.
            max_tokens: Max tokens override.
            **kwargs: Provider-specific parameters.

        Returns:
            Parsed dictionary matching the schema.
        """
        ...

    @abstractmethod
    async def close(self) -> None:
        """Clean up provider resources (HTTP clients, etc.)."""
        ...
