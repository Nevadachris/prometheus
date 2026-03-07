"""Tool registration and management.

The tool registry holds all available tools and provides methods
for listing, finding, and executing them. Tools are registered with
drive-satisfaction metadata so the decision engine can match drives
to appropriate actions.
"""

from __future__ import annotations

import logging
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry for entity tools.

    Manages tool registration, lookup, and execution.
    Tools are plugins that give the entity capabilities to interact
    with the external world.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool.

        Args:
            tool: The tool instance to register.

        Raises:
            ValueError: If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> bool:
        """Unregister a tool by name.

        Args:
            name: The tool name to remove.

        Returns:
            True if the tool was removed, False if not found.
        """
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> BaseTool | None:
        """Get a tool by name.

        Args:
            name: The tool name.

        Returns:
            The tool instance or None.
        """
        return self._tools.get(name)

    def list(self) -> list[dict[str, Any]]:
        """List all registered tools as dictionaries.

        Returns:
            List of tool metadata dictionaries (for prompt injection).
        """
        return [tool.to_dict() for tool in self._tools.values()]

    def list_for_drive(self, drive: str) -> list[dict[str, Any]]:
        """List tools that can satisfy a specific drive.

        Args:
            drive: The drive name to match.

        Returns:
            List of matching tool metadata dictionaries.
        """
        return [
            tool.to_dict() for tool in self._tools.values()
            if drive in tool.drives
        ]

    async def execute(self, name: str, **kwargs: Any) -> ToolResult:
        """Execute a tool by name.

        Args:
            name: The tool name.
            **kwargs: Tool-specific parameters.

        Returns:
            ToolResult from the tool execution.
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                error=f"Tool '{name}' not found",
            )

        try:
            result = await tool.execute(**kwargs)
            return result
        except Exception as e:
            logger.exception(f"Error executing tool '{name}'")
            return ToolResult(
                success=False,
                error=f"Tool execution error: {str(e)}",
            )

    @property
    def tool_count(self) -> int:
        """Number of registered tools."""
        return len(self._tools)

    @property
    def tool_names(self) -> list[str]:
        """Names of all registered tools."""
        return list(self._tools.keys())
