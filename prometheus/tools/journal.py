"""Journal tool — personal journaling for the entity.

Allows the entity to write personal journal entries, satisfying
expression and rest drives. Journal entries are stored as files
with timestamps.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult


class JournalTool(BaseTool):
    """Write personal journal entries.

    Journal entries are stored as timestamped text files in a
    dedicated journal directory. The entity can review past entries
    and use journaling as a form of reflection and self-expression.
    """

    def __init__(self, journal_dir: str = "data/journal") -> None:
        self._journal_dir = Path(journal_dir)
        self._journal_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "journal"

    @property
    def description(self) -> str:
        return "Write a personal journal entry for self-reflection"

    @property
    def drives(self) -> list[str]:
        return ["expression", "rest"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "entry": {
                    "type": "string",
                    "description": "The journal entry content",
                },
                "title": {
                    "type": "string",
                    "description": "Optional title for the entry",
                },
            },
            "required": ["entry"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Write a journal entry.

        Args:
            entry: The journal entry text.
            title: Optional title.

        Returns:
            ToolResult indicating success.
        """
        entry = kwargs.get("entry", "")
        title = kwargs.get("title", "")

        if not entry:
            return ToolResult(success=False, error="No journal entry provided")

        now = datetime.now(timezone.utc)
        filename = now.strftime("%Y-%m-%d_%H-%M-%S") + f"_{now.microsecond:06d}.md"
        file_path = self._journal_dir / filename

        content_parts = []
        content_parts.append(f"# {title or 'Journal Entry'}")
        content_parts.append(f"*{now.strftime('%Y-%m-%d %H:%M:%S UTC')}*")
        content_parts.append("")
        content_parts.append(entry)
        content_parts.append("")

        full_content = "\n".join(content_parts)

        try:
            file_path.write_text(full_content, encoding="utf-8")
            return ToolResult(
                success=True,
                output=f"Journal entry written: {filename}",
                metadata={
                    "filename": filename,
                    "path": str(file_path),
                    "length": len(entry),
                    "timestamp": now.isoformat(),
                },
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Failed to write journal: {str(e)}")

    async def read_recent(self, limit: int = 5) -> list[dict[str, str]]:
        """Read recent journal entries.

        Args:
            limit: Maximum entries to return.

        Returns:
            List of entry dictionaries with filename and content.
        """
        entries = sorted(self._journal_dir.glob("*.md"), reverse=True)[:limit]
        results = []
        for entry_path in entries:
            try:
                content = entry_path.read_text(encoding="utf-8")
                results.append({
                    "filename": entry_path.name,
                    "content": content,
                })
            except Exception:
                pass
        return results
