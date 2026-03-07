"""Memory consolidation — forgetting curve and importance-based retention.

Handles the transition of memories from working memory to long-term storage,
applies forgetting curves to reduce memory clutter, and strengthens important
memories through rehearsal.
"""

from __future__ import annotations

import math
import time
from typing import Any

from prometheus.memory.working import WorkingMemory, WorkingMemoryItem
from prometheus.memory.episodic import EpisodicMemory, Episode


class ConsolidationEngine:
    """Manages memory consolidation from working to long-term memory.

    Implements:
    - Transfer of working memory items to episodic memory
    - Ebbinghaus forgetting curve for memory decay
    - Importance-based retention decisions
    - Rehearsal strengthening
    """

    def __init__(
        self,
        episodic: EpisodicMemory,
        forgetting_rate: float = 0.01,
        importance_threshold: float = 0.3,
        consolidation_interval: float = 300.0,
    ) -> None:
        self._episodic = episodic
        self._forgetting_rate = forgetting_rate
        self._importance_threshold = importance_threshold
        self._consolidation_interval = consolidation_interval
        self._last_consolidation: float = time.time()

    def should_consolidate(self) -> bool:
        """Check if it's time for a consolidation pass."""
        elapsed = time.time() - self._last_consolidation
        return elapsed >= self._consolidation_interval

    async def consolidate(
        self,
        working_memory: WorkingMemory,
        current_emotions: dict[str, float] | None = None,
    ) -> list[str]:
        """Consolidate working memory items into episodic memory.

        Items above the importance threshold are stored as episodes.
        Items below the threshold are discarded (forgotten).

        Args:
            working_memory: The working memory to consolidate from.
            current_emotions: Current emotional state for tagging.

        Returns:
            List of episode IDs that were stored.
        """
        self._last_consolidation = time.time()
        stored_ids: list[str] = []
        emotions = current_emotions or {}

        items = working_memory.get_recent()
        for item in items:
            if item.importance >= self._importance_threshold:
                episode = Episode(
                    content=item.content,
                    timestamp=item.timestamp,
                    emotion_tag=self._derive_emotion_tag(emotions),
                    emotional_valence=emotions.get("valence", 0.0),
                    emotional_arousal=emotions.get("arousal", 0.0),
                    importance=item.importance,
                    source=item.item_type,
                    metadata=item.metadata,
                )
                episode_id = await self._episodic.store(episode)
                stored_ids.append(episode_id)

        return stored_ids

    async def consolidate_evicted(
        self,
        evicted_items: list[WorkingMemoryItem],
        current_emotions: dict[str, float] | None = None,
    ) -> list[str]:
        """Consolidate items that were evicted from working memory.

        Args:
            evicted_items: Items evicted from working memory.
            current_emotions: Current emotional state for tagging.

        Returns:
            List of episode IDs that were stored.
        """
        stored_ids: list[str] = []
        emotions = current_emotions or {}

        for item in evicted_items:
            if item.importance >= self._importance_threshold:
                episode = Episode(
                    content=item.content,
                    timestamp=item.timestamp,
                    emotion_tag=self._derive_emotion_tag(emotions),
                    emotional_valence=emotions.get("valence", 0.0),
                    emotional_arousal=emotions.get("arousal", 0.0),
                    importance=item.importance,
                    source=item.item_type,
                    metadata=item.metadata,
                )
                episode_id = await self._episodic.store(episode)
                stored_ids.append(episode_id)

        return stored_ids

    def calculate_retention(
        self,
        importance: float,
        age_seconds: float,
        access_count: int = 0,
        emotional_intensity: float = 0.0,
    ) -> float:
        """Calculate memory retention using a modified Ebbinghaus forgetting curve.

        R = e^(-t/S) where S = strength
        Strength is boosted by importance, access count, and emotional intensity.

        Args:
            importance: Memory importance (0.0-1.0).
            age_seconds: Age of the memory in seconds.
            access_count: Number of times the memory has been accessed.
            emotional_intensity: Emotional intensity at encoding.

        Returns:
            Retention probability (0.0-1.0).
        """
        # Memory strength is boosted by importance, rehearsal, and emotion
        strength = (
            1.0
            + importance * 5.0
            + access_count * 0.5
            + emotional_intensity * 3.0
        )

        # Forgetting curve: R = e^(-t * rate / strength)
        retention = math.exp(-age_seconds * self._forgetting_rate / strength)
        return max(0.0, min(1.0, retention))

    async def apply_forgetting(self) -> int:
        """Apply the forgetting curve to all episodic memories.

        Memories that fall below a retention threshold are deleted.

        Returns:
            Number of memories forgotten (deleted).
        """
        forgotten = 0
        episode_ids = await self._episodic.get_all_ids()

        for episode_id in episode_ids:
            episode = await self._episodic.retrieve_by_id(episode_id)
            if not episode:
                continue

            age = time.time() - episode.get("timestamp", time.time())
            importance = episode.get("importance", 0.5)
            access_count = episode.get("access_count", 0)
            emotional_intensity = abs(episode.get("emotional_valence", 0))

            retention = self.calculate_retention(
                importance=importance,
                age_seconds=age,
                access_count=access_count,
                emotional_intensity=emotional_intensity,
            )

            # Below minimum retention threshold — forget
            if retention < 0.1:
                await self._episodic.delete(episode_id)
                forgotten += 1
            elif retention < 0.5:
                # Reduce importance for fading memories
                new_importance = importance * retention
                await self._episodic.update_importance(episode_id, new_importance)

        return forgotten

    def _derive_emotion_tag(self, emotions: dict[str, float]) -> str:
        """Derive a human-readable emotion tag from emotional state.

        Args:
            emotions: Current emotional state dictionary.

        Returns:
            Simple emotion tag string.
        """
        discrete_emotions = {
            "joyful": emotions.get("joy", 0),
            "sad": emotions.get("sadness", 0),
            "angry": emotions.get("anger", 0),
            "anxious": emotions.get("fear", 0),
            "surprised": emotions.get("surprise", 0),
            "curious": emotions.get("curiosity_affect", 0),
            "content": emotions.get("contentment", 0),
        }

        dominant = max(discrete_emotions.items(), key=lambda x: x[1])
        if dominant[1] > 0.3:
            return dominant[0]

        valence = emotions.get("valence", 0)
        if valence > 0.3:
            return "positive"
        elif valence < -0.3:
            return "negative"
        return "neutral"

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of consolidation state."""
        return {
            "last_consolidation": self._last_consolidation,
            "consolidation_interval": self._consolidation_interval,
            "forgetting_rate": self._forgetting_rate,
            "importance_threshold": self._importance_threshold,
            "seconds_until_next": max(
                0.0,
                self._consolidation_interval - (time.time() - self._last_consolidation),
            ),
        }
