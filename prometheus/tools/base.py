"""Base tool class for the entity's action system.

Tools are capabilities the entity can use to interact with the world.
Each tool has drive-satisfaction metadata so the entity knows which
drives a tool can address.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Result of a tool execution."""

    success: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """Abstract base class for entity tools.

    All tools must define their name, description, the drives they satisfy,
    and a parameter schema so the entity (via LLM) can construct valid calls.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what this tool does."""
        ...

    @property
    @abstractmethod
    def drives(self) -> list[str]:
        """List of drives this tool satisfies when used."""
        ...

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON schema for the tool's parameters.

        Override this to define tool-specific parameters.
        Default is no parameters.
        """
        return {}

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given parameters.

        Args:
            **kwargs: Tool-specific parameters.

        Returns:
            ToolResult with success status and output.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """Convert tool metadata to a dictionary for prompt injection.

        Returns:
            Dictionary with tool name, description, drives, and parameters.
        """
        return {
            "name": self.name,
            "description": self.description,
            "drives": self.drives,
            "parameters": self.parameters,
        }
