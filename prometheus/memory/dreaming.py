"""Dreaming engine — rest-phase memory processing.

During rest phases (when the rest drive is high), the dreaming engine:
- Replays recent episodic memories
- Extracts patterns and themes
- Consolidates important memories to semantic memory
- Generates novel combinations ("dreams")
- Strengthens or prunes memory connections

A dream is composed by the background mind's LLM when one is attached, and
stored back as an episode (`source="dream"`) so dreams become retrievable
memories rather than a write-only side channel. With no LLM — or when the call
fails — composition falls back to the original connector-phrase concatenation,
the same two-tier defense the decision engine and goal spawner use. Which path
produced a dream is recorded in `Dream.origin`.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.llm.base import LLMProvider, Message, MessageRole
from prometheus.memory.episodic import EpisodicMemory, Episode
from prometheus.memory.semantic import SemanticMemory, Concept, Relation

logger = logging.getLogger(__name__)

# Episode sources the background mind's own output writes back. Excluded from
# dream input so dreams stay grounded in lived experience instead of recursing
# on previous dreams and summaries.
DERIVED_SOURCES: tuple[str, ...] = ("dream", "summary")

DREAM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "content": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
        "insights": {"type": "array", "items": {"type": "string"}},
        "emotional_tone": {
            "type": "string",
            "enum": ["positive", "negative", "neutral"],
        },
    },
    "required": ["content", "themes"],
}


class Dream(BaseModel):
    """A generated dream — a novel combination of memories."""

    content: str
    source_memories: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    emotional_tone: str = "neutral"
    timestamp: float = Field(default_factory=time.time)
    insights: list[str] = Field(default_factory=list)
    origin: str = "concatenation_fallback"
    """Provenance — how this dream was composed (`llm_composed` /
    `concatenation_fallback`). The dream-layer analogue of a decision's
    `parse_path`."""
    episode_id: str | None = None
    """ID of the episode this dream was stored as, when storage succeeded."""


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
        llm: LLMProvider | None = None,
        dream_importance: float = 0.4,
    ) -> None:
        self._episodic = episodic
        self._semantic = semantic
        self._llm = llm
        self._dream_importance = dream_importance
        self._recent_dreams: list[Dream] = []
        self._is_dreaming: bool = False
        self._dream_count: int = 0

    @property
    def is_dreaming(self) -> bool:
        """Whether the engine is currently in a dream cycle."""
        return self._is_dreaming

    @property
    def has_llm(self) -> bool:
        """Whether a background LLM is attached for real dream composition."""
        return self._llm is not None

    async def begin_dream_cycle(self, source_limit: int = 20) -> Dream | None:
        """Start a dream cycle by replaying and combining recent memories.

        Args:
            source_limit: How many recent episodes to draw the dream from.

        Returns:
            A Dream if one was generated, None if insufficient memories.
        """
        self._is_dreaming = True
        try:
            return await self._dream(source_limit)
        finally:
            self._is_dreaming = False

    async def _dream(self, source_limit: int) -> Dream | None:
        """Compose one dream. Wrapped by `begin_dream_cycle`'s state handling."""
        # Get recent episodes to replay
        recent = await self._episodic.retrieve_recent(
            limit=source_limit, exclude_sources=DERIVED_SOURCES,
        )
        if len(recent) < 2:
            return None

        # Extract themes from recent memories
        themes = self._extract_themes(recent)

        # Select memories to combine (weighted by importance and emotional intensity)
        selected = self._select_memories_for_dream(recent)
        if len(selected) < 2:
            return None

        # Determine emotional tone from source memories
        avg_valence = sum(m.get("emotional_valence", 0) for m in selected) / len(selected)
        if avg_valence > 0.3:
            tone = "positive"
        elif avg_valence < -0.3:
            tone = "negative"
        else:
            tone = "neutral"

        dream = await self._compose(selected, themes, tone)

        self._recent_dreams.append(dream)
        self._dream_count += 1

        # Keep only last 50 dreams
        if len(self._recent_dreams) > 50:
            self._recent_dreams = self._recent_dreams[-50:]

        await self._store_dream_episode(dream, importance=self._dream_importance)
        return dream

    async def _compose(
        self,
        selected: list[dict[str, Any]],
        themes: list[str],
        tone: str,
    ) -> Dream:
        """Compose dream content: background LLM first, concatenation second."""
        source_ids = [m.get("id", "") for m in selected]

        if self._llm is not None:
            try:
                result = await self._llm.generate_structured(
                    self._build_dream_messages(selected, themes),
                    schema=DREAM_SCHEMA,
                )
                dream = self._dream_from_result(result, source_ids, themes, tone)
                if dream is not None:
                    return dream
                logger.warning(
                    "[background] dream composition returned an unusable "
                    "payload; falling back to concatenation",
                )
            except Exception as exc:
                logger.warning(
                    "[background] dream composition failed (%s); falling back "
                    "to concatenation", exc,
                )

        return Dream(
            content=self._combine_memories(selected),
            source_memories=source_ids,
            themes=themes,
            emotional_tone=tone,
            origin="concatenation_fallback",
        )

    def _build_dream_messages(
        self, selected: list[dict[str, Any]], themes: list[str],
    ) -> list[Message]:
        """Build the LLM messages that turn episodes into a dream."""
        fragments = "\n".join(
            f"  - [{m.get('emotion_tag') or 'neutral'}] {str(m.get('content', ''))[:300]}"
            for m in selected
        )
        theme_line = ", ".join(themes[:6]) if themes else "none obvious"
        system = (
            "You are the sleeping mind of an autonomous digital entity. You "
            "recombine the day's memories the way dreams do: associatively, "
            "compressing and distorting, finding connections waking thought "
            "missed. You are not narrating or summarizing — you are dreaming."
        )
        user = (
            f"Memory fragments from your recent experience:\n{fragments}\n\n"
            f"Recurring words across those memories: {theme_line}\n\n"
            "Compose ONE dream from these fragments. Respond with JSON only:\n"
            '{"content": "the dream itself, 3-6 sentences, first person, '
            'present tense", '
            '"themes": ["theme", ...], '
            '"insights": ["a connection between these memories you had not '
            'noticed", ...], '
            '"emotional_tone": "positive"|"negative"|"neutral"}\n\n'
            "Rules:\n"
            "- content blends at least two fragments into one scene\n"
            "- 1-5 themes, short noun phrases\n"
            "- 0-3 insights; each must be something the fragments actually "
            "support, not invented fact\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    def _dream_from_result(
        self,
        result: dict[str, Any],
        source_ids: list[str],
        fallback_themes: list[str],
        fallback_tone: str,
    ) -> Dream | None:
        """Validate a structured dream payload into a Dream, or None."""
        if not isinstance(result, dict):
            return None
        content = str(result.get("content") or "").strip()
        if not content:
            return None

        def _strings(key: str, cap: int) -> list[str]:
            raw = result.get(key)
            if not isinstance(raw, list):
                return []
            return [str(v).strip() for v in raw if str(v).strip()][:cap]

        themes = _strings("themes", 5) or fallback_themes
        tone = str(result.get("emotional_tone") or "").strip().lower()
        if tone not in ("positive", "negative", "neutral"):
            tone = fallback_tone

        return Dream(
            content=content[:2000],
            source_memories=source_ids,
            themes=themes,
            emotional_tone=tone,
            insights=_strings("insights", 3),
            origin="llm_composed",
        )

    async def _store_dream_episode(
        self, dream: Dream, importance: float = 0.4,
    ) -> str | None:
        """Store a dream as an episode so it becomes a retrievable memory.

        Low-moderate importance: dreams should surface in recall without
        outranking things that actually happened. Storage failure is logged and
        swallowed — a lost dream must never take the caller down.
        """
        valence = {"positive": 0.4, "negative": -0.4}.get(dream.emotional_tone, 0.0)
        insight_text = (
            "\nInsights: " + "; ".join(dream.insights) if dream.insights else ""
        )
        episode = Episode(
            content=f"[Dream] {dream.content}{insight_text}",
            timestamp=dream.timestamp,
            emotion_tag=dream.emotional_tone,
            emotional_valence=valence,
            emotional_arousal=0.2,
            importance=importance,
            source="dream",
            associations=list(dream.source_memories),
        )
        try:
            dream.episode_id = await self._episodic.store(episode)
        except Exception:
            logger.exception("[background] failed to store dream as an episode")
            return None
        return dream.episode_id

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

    async def consolidate_to_semantic(self, limit: int = 20) -> int:
        """Extract knowledge from episodic memories and store in semantic memory.

        Looks for recurring topics and concepts across episodes and
        creates semantic memory entries for them.

        This word-frequency pass is the background mind's fallback tier: it
        runs when the LLM extraction in `BackgroundCognition` fails or returns
        nothing usable, so a bad structured-output day still deposits *some*
        structure rather than silently leaving the graph empty.

        Args:
            limit: How many recent episodes to mine.

        Returns:
            Number of new concepts/relations added.
        """
        recent = await self._episodic.retrieve_recent(
            limit=limit, exclude_sources=DERIVED_SOURCES,
        )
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
            "has_llm": self.has_llm,
            "total_dreams": self._dream_count,
            "recent_dream_count": len(self._recent_dreams),
            "recent_dreams": [
                {
                    "content": d.content[:400],
                    "themes": d.themes[:5],
                    "insights": d.insights[:3],
                    "emotional_tone": d.emotional_tone,
                    "origin": d.origin,
                    "episode_id": d.episode_id,
                    "timestamp": d.timestamp,
                }
                for d in self._recent_dreams[-5:]
            ],
        }
