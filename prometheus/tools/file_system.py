"""File system tool — allows the entity to read and write local files.

Reading satisfies curiosity and competence; writing satisfies expression
(writing about work is not the work — see `prometheus/core/execution.py`).
Operations are restricted to a configurable base directory for safety.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult


class FileReadTool(BaseTool):
    """Read a file from the local filesystem."""

    def __init__(self, base_dir: str = "data/workspace") -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read a file from the local filesystem"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "competence"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace directory",
                },
            },
            "required": ["path"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Read a file.

        Args:
            path: File path relative to the base directory.

        Returns:
            ToolResult with file contents or error.
        """
        rel_path = kwargs.get("path", "")
        if not rel_path:
            return ToolResult(success=False, error="No file path provided")

        file_path = (self._base_dir / rel_path).resolve()

        # Security: ensure path doesn't escape base directory
        if not str(file_path).startswith(str(self._base_dir.resolve())):
            return ToolResult(success=False, error="Access denied: path outside workspace")

        if not file_path.exists():
            return ToolResult(success=False, error=f"File not found: {rel_path}")

        if not file_path.is_file():
            return ToolResult(success=False, error=f"Not a file: {rel_path}")

        try:
            content = file_path.read_text(encoding="utf-8")
            # Truncate very large files
            if len(content) > 10000:
                content = content[:10000] + "\n... (truncated)"
            return ToolResult(
                success=True,
                output=content,
                metadata={"path": str(rel_path), "size": file_path.stat().st_size},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Error reading file: {str(e)}")


class FileWriteTool(BaseTool):
    """Write content to a file on the local filesystem."""

    def __init__(self, base_dir: str = "data/workspace") -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file"

    @property
    def drives(self) -> list[str]:
        # Expression only. Writing about work is expression; competence is
        # paid for work that ran (see prometheus/core/execution.py, F2). The
        # list also decides which drives a FAILED write frustrates, so leaving
        # competence here would mean a failed write cost competence that a
        # successful one never paid.
        return ["expression"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace directory",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file",
                },
            },
            "required": ["path", "content"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Write to a file.

        Args:
            path: File path relative to the base directory.
            content: Content to write.

        Returns:
            ToolResult indicating success or failure.
        """
        rel_path = kwargs.get("path", "")
        content = kwargs.get("content", "")

        if not rel_path:
            return ToolResult(success=False, error="No file path provided")

        file_path = (self._base_dir / rel_path).resolve()

        # Security: ensure path doesn't escape base directory
        if not str(file_path).startswith(str(self._base_dir.resolve())):
            return ToolResult(success=False, error="Access denied: path outside workspace")

        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return ToolResult(
                success=True,
                output=f"Successfully wrote {len(content)} characters to {rel_path}",
                metadata={"path": str(rel_path), "size": len(content)},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Error writing file: {str(e)}")
