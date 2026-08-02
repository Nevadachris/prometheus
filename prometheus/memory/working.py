"""Working memory — active context with capacity limits.

Working memory is a sliding window of recent thoughts, perceptions, and events.
When capacity is exceeded, items are prioritized by importance and recency,
forcing the system to focus on what matters most.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

from pydantic import BaseModel, Field


class WorkingMemoryItem(BaseModel):
    """A single item in working memory."""

    content: str
    item_type: str = "thought"  # thought, perception, event, action, message
    importance: float = 0.5     # 0.0-1.0, higher = more important
    timestamp: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def age(self) -> float:
        """Age of this item in seconds."""
        return time.time() - self.timestamp

    @property
    def priority(self) -> float:
        """Priority score combining importance and recency.

        Newer items and more important items get higher priority.
        Recency decays exponentially.
        """
        recency = 1.0 / (1.0 + self.age * 0.01)
        return self.importance * 0.6 + recency * 0.4


class WorkingMemory:
    """Sliding context window with capacity limits.

    When the window is full, the lowest-priority items are evicted.
    Evicted items can be passed to consolidation for long-term storage.
    """

    def __init__(self, capacity: int = 10) -> None:
        self._capacity = capacity
        self._items: list[WorkingMemoryItem] = []
        self._eviction_callbacks: list[Any] = []

    @property
    def capacity(self) -> int:
        """Maximum number of items in working memory."""
        return self._capacity

    @property
    def size(self) -> int:
        """Current number of items."""
        return len(self._items)

    @property
    def is_full(self) -> bool:
        """Whether working memory is at capacity."""
        return len(self._items) >= self._capacity

    def add(
        self,
        content: str,
        item_type: str = "thought",
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> list[WorkingMemoryItem]:
        """Add an item to working memory.

        If at capacity, the lowest-priority item is evicted.

        Args:
            content: The content of the memory item.
            item_type: Type of item (thought, perception, event, action, message).
            importance: Importance score (0.0-1.0).
            metadata: Additional metadata.

        Returns:
            List of evicted items (empty if none were evicted).
        """
        item = WorkingMemoryItem(
            content=content,
            item_type=item_type,
            importance=max(0.0, min(1.0, importance)),
            metadata=metadata or {},
        )

        evicted: list[WorkingMemoryItem] = []

        if self.is_full:
            # Find the lowest priority item to evict
            sorted_items = sorted(self._items, key=lambda x: x.priority)
            if sorted_items and sorted_items[0].priority < item.priority:
                evicted_item = sorted_items[0]
                self._items.remove(evicted_item)
                evicted.append(evicted_item)
            elif sorted_items:
                # New item is lower priority than everything; still add but evict it conceptually
                # Actually, we should still add it and evict the lowest
                evicted_item = sorted_items[0]
                self._items.remove(evicted_item)
                evicted.append(evicted_item)

        self._items.append(item)
        return evicted

    def get_recent(self, n: int | None = None) -> list[WorkingMemoryItem]:
        """Get the most recent items.

        Args:
            n: Number of items to return. None returns all.

        Returns:
            List of items, most recent first.
        """
        sorted_items = sorted(self._items, key=lambda x: x.timestamp, reverse=True)
        if n is not None:
            return sorted_items[:n]
        return sorted_items

    def get_by_type(self, item_type: str) -> list[WorkingMemoryItem]:
        """Get all items of a specific type.

        Args:
            item_type: The type to filter by.

        Returns:
            List of matching items, most recent first.
        """
        filtered = [item for item in self._items if item.item_type == item_type]
        return sorted(filtered, key=lambda x: x.timestamp, reverse=True)

    def get_context_strings(self, n: int | None = None) -> list[str]:
        """Get recent items as plain strings for prompt injection.

        Args:
            n: Number of items. None returns all.

        Returns:
            List of content strings, most recent first.
        """
        items = self.get_recent(n)
        return [item.content for item in items]

    def get_by_priority(self, n: int | None = None) -> list[WorkingMemoryItem]:
        """Get items sorted by priority (highest first).

        Args:
            n: Number of items. None returns all.

        Returns:
            List of items sorted by priority.
        """
        sorted_items = sorted(self._items, key=lambda x: x.priority, reverse=True)
        if n is not None:
            return sorted_items[:n]
        return sorted_items

    def contains(self, content: str) -> bool:
        """Check if working memory contains an item with the given content."""
        return any(item.content == content for item in self._items)

    def snapshot_items(self) -> list[WorkingMemoryItem]:
        """Get deep copies of all items for persistence.

        Returns:
            All items, most recent first, detached from this instance.
        """
        return [item.model_copy(deep=True) for item in self.get_recent()]

    def restore(self, items: Iterable[WorkingMemoryItem]) -> int:
        """Replace the contents of working memory with persisted items.

        If more items are supplied than capacity allows (e.g. the snapshot was
        taken under a larger configured capacity), the highest-priority items
        are kept — the same rule eviction uses.

        Args:
            items: Items to restore.

        Returns:
            The number of items actually held after the restore.
        """
        restored = [item.model_copy(deep=True) for item in items]
        restored.sort(key=lambda x: x.priority, reverse=True)
        self._items = restored[: self._capacity]
        return len(self._items)

    def clear(self) -> list[WorkingMemoryItem]:
        """Clear all items from working memory.

        Returns:
            All evicted items.
        """
        evicted = list(self._items)
        self._items.clear()
        return evicted

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of working memory state.

        Returns:
            Dictionary with size, capacity, and item summaries.
        """
        type_counts: dict[str, int] = {}
        for item in self._items:
            type_counts[item.item_type] = type_counts.get(item.item_type, 0) + 1

        return {
            "size": self.size,
            "capacity": self._capacity,
            "is_full": self.is_full,
            "type_counts": type_counts,
            "items": [
                {
                    "content": item.content[:100],
                    "type": item.item_type,
                    "importance": item.importance,
                    "age_seconds": item.age,
                }
                for item in self.get_recent()
            ],
        }
