"""Dreaming engine — rest-phase memory processing.

During rest phases (when the rest drive is high), the dreaming engine:
- Replays recent episodic memories
- Extracts patterns and themes
- Consolidates important memories to semantic memory
- Generates novel combinations ("dreams")
- Strengthens or prunes memory connections
"""

from __future__ import annotations

import random
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory, Concept, Relation


class Dream(BaseModel):
    """A generated dream — a novel combination of memories."""

    content: str
    source_memories: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    emotional_tone: str = "neutral"
    timestamp: float = Field(default_factory=time.time)
    insights: list[str] = Field(default_factory=list)


class DreamingEngine:
    """Rest-phase processing that replays and consolidates memories.

    The dreaming engine activates when the entity's rest drive is high.
    It processes recent memories, extracts patterns, and can generate
    novel combinations that represent "dreams."
    """

    def __init__(
        self,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
    ) -> None:
        self._episodic = episodic
        self._semantic = semantic
        self._recent_dreams: list[Dream] = []
        self._is_dreaming: bool = False
        self._dream_count: int = 0

    @property
    def is_dreaming(self) -> bool:
        """Whether the engine is currently in a dream cycle."""
        return self._is_dreaming

    async def begin_dream_cycle(self) -> Dream | None:
        """Start a dream cycle by replaying and combining recent memories.

        Returns:
            A Dream if one was generated, None if insufficient memories.
        """
        self._is_dreaming = True

        # Get recent episodes to replay
        recent = await self._episodic.retrieve_recent(limit=20)
        if len(recent) < 2:
            self._is_dreaming = False
            return None

        # Extract themes from recent memories
        themes = self._extract_themes(recent)

        # Select memories to combine (weighted by importance and emotional intensity)
        selected = self._select_memories_for_dream(recent)
        if len(selected) < 2:
            self._is_dreaming = False
            return None

        # Generate dream content by combining memory elements
        dream_content = self._combine_memories(selected)

        # Determine emotional tone from source memories
        avg_valence = sum(m.get("emotional_valence", 0) for m in selected) / len(selected)
        if avg_valence > 0.3:
            tone = "positive"
        elif avg_valence < -0.3:
            tone = "negative"
        else:
            tone = "neutral"

        dream = Dream(
            content=dream_content,
            source_memories=[m.get("id", "") for m in selected],
            themes=themes,
            emotional_tone=tone,
        )

        self._recent_dreams.append(dream)
        self._dream_count += 1

        # Keep only last 50 dreams
        if len(self._recent_dreams) > 50:
            self._recent_dreams = self._recent_dreams[-50:]

        self._is_dreaming = False
        return dream

    async def extract_patterns(self) -> list[dict[str, Any]]:
        """Extract recurring patterns from recent episodic memories.

        Identifies topics, emotions, and behaviors that appear frequently.

        Returns:
            List of pattern dictionaries.
        """
        recent = await self._episodic.retrieve_recent(limit=30)
        if not recent:
            return []

        # Count recurring emotion tags
        emotion_counts: dict[str, int] = {}
        for ep in recent:
            tag = ep.get("emotion_tag", "neutral")
            emotion_counts[tag] = emotion_counts.get(tag, 0) + 1

        # Find dominant emotional pattern
        patterns: list[dict[str, Any]] = []
        if emotion_counts:
            dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])
            if dominant_emotion[1] >= 3:
                patterns.append({
                    "type": "emotional_pattern",
                    "description": f"Frequently feeling {dominant_emotion[0]}",
                    "frequency": dominant_emotion[1],
                    "total_memories": len(recent),
                })

        # Count source types (what kinds of activities are common)
        source_counts: dict[str, int] = {}
        for ep in recent:
            source = ep.get("source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1

        for source, count in source_counts.items():
            if count >= 3:
                patterns.append({
                    "type": "activity_pattern",
                    "description": f"Frequent {source} activity",
                    "frequency": count,
                    "total_memories": len(recent),
                })

        return patterns

    async def consolidate_to_semantic(self) -> int:
        """Extract knowledge from episodic memories and store in semantic memory.

        Looks for recurring topics and concepts across episodes and
        creates semantic memory entries for them.

        Returns:
            Number of new concepts/relations added.
        """
        recent = await self._episodic.retrieve_recent(limit=20)
        if not recent:
            return 0

        added = 0
        themes = self._extract_themes(recent)

        for theme in themes:
            concept = Concept(
                name=theme,
                category="topic",
                confidence=0.5,
                source="dream_consolidation",
            )
            await self._semantic.add_concept(concept)
            added += 1

        # Create relations between co-occurring themes
        for i, theme_a in enumerate(themes):
            for theme_b in themes[i + 1:]:
                relation = Relation(
                    subject=theme_a,
                    predicate="related_to",
                    object=theme_b,
                    confidence=0.4,
                    source="dream_consolidation",
                )
                await self._semantic.add_relation(relation)
                added += 1

        return added

    def get_recent_dreams(self, limit: int = 5) -> list[Dream]:
        """Get recent dreams.

        Args:
            limit: Maximum number of dreams to return.

        Returns:
            List of recent dreams, newest first.
        """
        return list(reversed(self._recent_dreams[-limit:]))

    def _extract_themes(self, episodes: list[dict[str, Any]]) -> list[str]:
        """Extract common themes from a set of episodes.

        Simple keyword extraction based on word frequency across episodes.

        Args:
            episodes: List of episode dictionaries.

        Returns:
            List of theme strings.
        """
        # Count word frequency across all episodes
        word_counts: dict[str, int] = {}
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "shall",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "as", "into", "through", "during", "before", "after", "above",
            "below", "between", "out", "off", "over", "under", "again",
            "further", "then", "once", "here", "there", "when", "where",
            "why", "how", "all", "both", "each", "few", "more", "most",
            "other", "some", "such", "no", "nor", "not", "only", "own",
            "same", "so", "than", "too", "very", "just", "because", "but",
            "and", "or", "if", "while", "about", "up", "it", "its", "i",
            "my", "me", "we", "our", "you", "your", "he", "she", "they",
            "them", "this", "that", "these", "those", "what", "which",
        }

        for ep in episodes:
            content = ep.get("content", "").lower()
            words = content.split()
            for word in words:
                cleaned = word.strip(".,!?;:'\"()[]{}").lower()
                if len(cleaned) > 3 and cleaned not in stop_words:
                    word_counts[cleaned] = word_counts.get(cleaned, 0) + 1

        # Return top words that appear more than once
        themes = [
            word for word, count in sorted(
                word_counts.items(), key=lambda x: x[1], reverse=True
            )
            if count > 1
        ]
        return themes[:10]

    def _select_memories_for_dream(
        self, episodes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Select memories to combine in a dream.

        Weighted selection favoring important and emotional memories.

        Args:
            episodes: Available episodes.

        Returns:
            Selected episodes for dream combination.
        """
        if len(episodes) <= 3:
            return episodes

        # Weight by importance + emotional intensity
        weighted = []
        for ep in episodes:
            weight = (
                ep.get("importance", 0.5)
                + abs(ep.get("emotional_valence", 0)) * 0.5
                + 0.1  # Minimum weight
            )
            weighted.append((ep, weight))

        # Select 2-4 memories weighted by importance
        num_select = min(4, len(weighted))
        selected = []
        remaining = list(weighted)

        for _ in range(num_select):
            if not remaining:
                break
            total_weight = sum(w for _, w in remaining)
            if total_weight <= 0:
                break

            r = random.random() * total_weight
            cumulative = 0.0
            for i, (ep, weight) in enumerate(remaining):
                cumulative += weight
                if cumulative >= r:
                    selected.append(ep)
                    remaining.pop(i)
                    break

        return selected

    def _combine_memories(self, episodes: list[dict[str, Any]]) -> str:
        """Combine memory contents into a dream narrative.

        Args:
            episodes: Episodes to combine.

        Returns:
            Combined dream content string.
        """
        contents = [ep.get("content", "") for ep in episodes if ep.get("content")]
        if not contents:
            return "A vague, formless dream..."

        # Simple combination — in a full system, this would use the LLM
        parts = []
        for i, content in enumerate(contents):
            if i == 0:
                parts.append(f"Fragments of memory: {content}")
            else:
                connectors = [
                    "...which shifts into...",
                    "...blending with...",
                    "...connected to...",
                    "...transforming into...",
                ]
                connector = connectors[i % len(connectors)]
                parts.append(f"{connector} {content}")

        return " ".join(parts)

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of the dreaming engine state."""
        return {
            "is_dreaming": self._is_dreaming,
            "total_dreams": self._dream_count,
            "recent_dream_count": len(self._recent_dreams),
            "recent_dreams": [
                {
                    "themes": d.themes[:5],
                    "emotional_tone": d.emotional_tone,
                    "timestamp": d.timestamp,
                }
                for d in self._recent_dreams[-5:]
            ],
        }
