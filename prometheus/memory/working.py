"""Working memory — active context with capacity limits.

Working memory is a sliding window of recent thoughts, perceptions, and events.
When capacity is exceeded, items are prioritized by importance and recency,
forcing the system to focus on what matters most.

It also dedupes on add. Working memory re-enters the prompt every tick, so a
thought the entity keeps having does not merely take one of ten slots — it
takes several, and each copy arrives fresh, which is how a belief outlives the
thing that caused it. A run kept narrating "execution restrictions" for 200+
ticks after the defect behind it was fixed, partly because near-identical
working-memory items re-injected themselves every tick (finding F6). A new item
similar enough (`memory.working_memory_dedupe_threshold`, symmetric content-word
overlap from `core/similarity` — the same reading the duplicate-goal guard uses)
to one already held refreshes and boosts that item instead of adding a copy, so
repetition makes an item *more salient* without letting it crowd the window.
Every merge is recorded on the surviving item and drained by the loop into a
`memory.working_deduped` event.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

from pydantic import BaseModel, Field

from prometheus.core.similarity import content_words, text_similarity

# Similarity at or above which a new item is the item the entity already has.
DEFAULT_DEDUPE_THRESHOLD = 0.8

# Below this many content words, a similarity score is not a claim. Jaccard on
# a one-word item is binary — any two items sharing their single word score
# 1.0 — so "Item 1" and "Item 2" would read as the same thought. Two items are
# the same thought only if there is enough vocabulary for that to mean
# something.
MIN_DEDUPE_CONTENT_WORDS = 3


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


class DuplicateMerge(BaseModel):
    """One add that refreshed an existing item instead of adding a copy.

    The audit trail for a suppression: what arrived, what it merged into, how
    alike they were, and how many times this item has now recurred. Drained by
    the consciousness loop once per tick into a `memory.working_deduped` event.
    """

    content: str
    """The item that arrived (truncated) — the copy that was not added."""

    merged_into: str
    """The content of the surviving item after the merge (truncated)."""

    item_type: str
    similarity: float
    repeats: int
    """How many times this item has now been re-added, including this one."""

    importance_before: float
    importance_after: float
    timestamp: float = Field(default_factory=time.time)


class WorkingMemory:
    """Sliding context window with capacity limits.

    When the window is full, the lowest-priority items are evicted.
    Evicted items can be passed to consolidation for long-term storage.

    Adds are deduplicated: an item sufficiently similar to one already held
    refreshes it rather than joining it (see the module docstring and finding
    F6).
    """

    def __init__(
        self,
        capacity: int = 10,
        dedupe_threshold: float = DEFAULT_DEDUPE_THRESHOLD,
    ) -> None:
        self._capacity = capacity
        self._dedupe_threshold = dedupe_threshold
        self._items: list[WorkingMemoryItem] = []
        self._eviction_callbacks: list[Any] = []
        self._merges: list[DuplicateMerge] = []
        self._merge_count: int = 0

    @property
    def capacity(self) -> int:
        """Maximum number of items in working memory."""
        return self._capacity

    @property
    def dedupe_threshold(self) -> float:
        """Similarity at or above which an add merges instead of appending.

        Above 1.0 disables deduplication entirely, since a fraction cannot
        reach it — the pre-F6 behaviour, kept reachable by configuration.
        """
        return self._dedupe_threshold

    @property
    def merge_count(self) -> int:
        """How many adds have been absorbed by an existing item."""
        return self._merge_count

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

        If an item this similar is already held, it is refreshed and boosted
        instead — nothing is added and nothing is evicted. If at capacity, the
        lowest-priority item is evicted.

        Args:
            content: The content of the memory item.
            item_type: Type of item (thought, perception, event, action, message).
            importance: Importance score (0.0-1.0).
            metadata: Additional metadata.

        Returns:
            List of evicted items (empty if none were evicted, and always empty
            when the add merged into an existing item).
        """
        item = WorkingMemoryItem(
            content=content,
            item_type=item_type,
            importance=max(0.0, min(1.0, importance)),
            metadata=metadata or {},
        )

        duplicate = self._find_duplicate(item)
        if duplicate is not None:
            self._absorb(duplicate[0], item, similarity=duplicate[1])
            return []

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

    def _find_duplicate(
        self, candidate: WorkingMemoryItem,
    ) -> tuple[WorkingMemoryItem, float] | None:
        """The held item this one is a repeat of and how alike they are, if any.

        Only items of the same `item_type` are compared. A thought about
        running a script and the `[Action]` record of having run it share most
        of their vocabulary while saying completely different things — one is
        an intention and the other is evidence — and merging them would lose
        the distinction this architecture spent Phase D building.
        """
        if self._dedupe_threshold > 1.0:
            return None
        if len(content_words(candidate.content)) < MIN_DEDUPE_CONTENT_WORDS:
            return None
        best: WorkingMemoryItem | None = None
        best_score = 0.0
        for existing in self._items:
            if existing.item_type != candidate.item_type:
                continue
            if len(content_words(existing.content)) < MIN_DEDUPE_CONTENT_WORDS:
                continue
            score = text_similarity(existing.content, candidate.content)
            if score >= self._dedupe_threshold and score > best_score:
                best, best_score = existing, score
        return (best, best_score) if best is not None else None

    def _absorb(
        self,
        existing: WorkingMemoryItem,
        candidate: WorkingMemoryItem,
        *,
        similarity: float,
    ) -> None:
        """Refresh and boost `existing` with a repeat of itself.

        The item keeps its slot and its history, takes the newer phrasing and
        the higher importance, and its recency clock restarts — so a thought
        the entity keeps having stays in front of it without occupying the
        whole window. `repeats` and `first_seen` ride in the item's metadata,
        which means they survive into the self-state snapshot: how long the
        entity has been circling one idea is a fact about the entity, not about
        the process.
        """
        importance_before = existing.importance
        repeats = int(existing.metadata.get("repeats", 1)) + 1

        existing.metadata.setdefault("first_seen", existing.timestamp)
        existing.metadata.update(
            {k: v for k, v in candidate.metadata.items() if k not in ("repeats", "first_seen")}
        )
        existing.metadata["repeats"] = repeats
        existing.content = candidate.content
        existing.importance = max(existing.importance, candidate.importance)
        existing.timestamp = candidate.timestamp

        self._merge_count += 1
        self._merges.append(DuplicateMerge(
            content=candidate.content[:200],
            merged_into=existing.content[:200],
            item_type=existing.item_type,
            similarity=round(similarity, 4),
            repeats=repeats,
            importance_before=importance_before,
            importance_after=existing.importance,
        ))
        # The buffer is drained every tick; cap it so a loop with no drainer
        # (a bare WorkingMemory in a test, an embedder) cannot grow forever.
        self._merges = self._merges[-50:]

    def drain_merges(self) -> list[DuplicateMerge]:
        """Take the merges recorded since the last drain.

        The loop calls this once per tick and writes one
        `memory.working_deduped` event per merge. Draining rather than
        callbacks keeps this module free of the event system: working memory is
        a data structure, and a data structure that needs an event bus injected
        to be correct is harder to reuse and harder to test.
        """
        drained = self._merges
        self._merges = []
        return drained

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
            "dedupe_threshold": self._dedupe_threshold,
            "merges": self._merge_count,
            "type_counts": type_counts,
            "items": [
                {
                    "content": item.content[:100],
                    "type": item.item_type,
                    "importance": item.importance,
                    "age_seconds": item.age,
                    "repeats": int(item.metadata.get("repeats", 1)),
                }
                for item in self.get_recent()
            ],
        }
