"""Episodic memory — ChromaDB-backed memory of experiences.

Stores timestamped experiences with emotional tags, importance scores,
and supports associative retrieval via embedding similarity.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Iterable

import chromadb
from pydantic import BaseModel, Field


class Episode(BaseModel):
    """A single episodic memory."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    timestamp: float = Field(default_factory=time.time)
    emotion_tag: str = ""
    emotional_valence: float = 0.0
    emotional_arousal: float = 0.0
    importance: float = 0.5
    source: str = ""            # What triggered this memory (action, perception, etc.)
    associations: list[str] = Field(default_factory=list)  # IDs of related episodes
    access_count: int = 0
    last_accessed: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_retrieval_dict(self) -> dict[str, Any]:
        """Convert to a dictionary suitable for retrieval results."""
        return {
            "id": self.id,
            "content": self.content,
            "timestamp": self.timestamp,
            "emotion_tag": self.emotion_tag,
            "emotional_valence": self.emotional_valence,
            "emotional_arousal": self.emotional_arousal,
            "importance": self.importance,
            "source": self.source,
            "access_count": self.access_count,
        }


class EpisodicMemory:
    """ChromaDB-backed episodic memory store.

    Stores experiences as vector embeddings for semantic similarity retrieval,
    with metadata for emotional context, importance scoring, and timestamps.
    """

    def __init__(self, db_path: str = "data/chroma", collection_name: str = "episodes") -> None:
        self._db_path = db_path
        self._client = chromadb.PersistentClient(path=db_path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    async def store(self, episode: Episode) -> str:
        """Store an episode in memory.

        Args:
            episode: The episode to store.

        Returns:
            The episode ID.
        """
        metadata = {
            "timestamp": episode.timestamp,
            "emotion_tag": episode.emotion_tag,
            "emotional_valence": episode.emotional_valence,
            "emotional_arousal": episode.emotional_arousal,
            "importance": episode.importance,
            "source": episode.source,
            "access_count": episode.access_count,
            "last_accessed": episode.last_accessed,
        }

        self._collection.add(
            ids=[episode.id],
            documents=[episode.content],
            metadatas=[metadata],
        )

        return episode.id

    async def retrieve(
        self,
        query: str,
        limit: int = 5,
        min_importance: float = 0.0,
        emotional_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve episodes by semantic similarity.

        Args:
            query: Text to find similar episodes for.
            limit: Maximum number of results.
            min_importance: Minimum importance score filter.
            emotional_filter: Optional emotional state for mood-congruent retrieval.

        Returns:
            List of episode dictionaries sorted by relevance.
        """
        where_filter = None
        if min_importance > 0:
            where_filter = {"importance": {"$gte": min_importance}}

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=limit,
                where=where_filter,
            )
        except Exception:
            # If ChromaDB query fails (e.g., empty collection), return empty
            return []

        episodes = []
        if results and results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            documents = results["documents"][0] if results["documents"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results.get("distances") else []

            for i, doc_id in enumerate(ids):
                meta = metadatas[i] if i < len(metadatas) else {}
                episode_dict = {
                    "id": doc_id,
                    "content": documents[i] if i < len(documents) else "",
                    "timestamp": meta.get("timestamp", 0),
                    "emotion_tag": meta.get("emotion_tag", ""),
                    "emotional_valence": meta.get("emotional_valence", 0),
                    "emotional_arousal": meta.get("emotional_arousal", 0),
                    "importance": meta.get("importance", 0),
                    "source": meta.get("source", ""),
                    "distance": distances[i] if i < len(distances) else 1.0,
                }
                episodes.append(episode_dict)

                # Update access count
                self._collection.update(
                    ids=[doc_id],
                    metadatas=[{
                        **meta,
                        "access_count": meta.get("access_count", 0) + 1,
                        "last_accessed": time.time(),
                    }],
                )

        # Mood-congruent retrieval: memories whose emotional valence matches
        # the current state get a relevance boost, and the boost actually
        # re-ranks the results (distance is cosine distance — lower is more
        # similar — so the boost subtracts from it). Before Phase 2 the boost
        # was computed and never read; a no-op is worse than absence.
        if emotional_filter and episodes:
            target_valence = emotional_filter.get("valence", 0)
            for ep in episodes:
                valence_match = 1.0 - abs(ep.get("emotional_valence", 0) - target_valence)
                ep["relevance_boost"] = valence_match * 0.2
            episodes.sort(
                key=lambda ep: ep.get("distance", 1.0) - ep.get("relevance_boost", 0.0),
            )

        return episodes

    async def retrieve_by_id(self, episode_id: str) -> dict[str, Any] | None:
        """Retrieve a specific episode by ID.

        Args:
            episode_id: The episode ID.

        Returns:
            Episode dictionary or None if not found.
        """
        try:
            results = self._collection.get(ids=[episode_id])
            if results and results["ids"]:
                meta = results["metadatas"][0] if results["metadatas"] else {}
                return {
                    "id": episode_id,
                    "content": results["documents"][0] if results["documents"] else "",
                    **meta,
                }
        except Exception:
            pass
        return None

    async def retrieve_recent(
        self,
        limit: int = 10,
        exclude_sources: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Retrieve the most recent episodes.

        Args:
            limit: Maximum number of results.
            exclude_sources: Episode sources to leave out (e.g. "dream",
                "summary" when gathering lived experience for the background
                mind to work on).

        Returns:
            List of recent episodes sorted by timestamp (newest first).
        """
        episodes = self._all_episodes(exclude_sources)
        episodes.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
        return episodes[:limit]

    async def retrieve_oldest(
        self,
        limit: int = 20,
        older_than: float | None = None,
        exclude_sources: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Retrieve the oldest episodes — the compression candidates.

        Args:
            limit: Maximum number of results.
            older_than: Only return episodes with a timestamp below this.
            exclude_sources: Episode sources to leave out.

        Returns:
            List of episodes sorted by timestamp (oldest first).
        """
        episodes = self._all_episodes(exclude_sources)
        if older_than is not None:
            episodes = [e for e in episodes if e.get("timestamp", 0) < older_than]
        episodes.sort(key=lambda x: x.get("timestamp", 0))
        return episodes[:limit]

    def _all_episodes(
        self, exclude_sources: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Fetch every episode as a plain dict.

        ChromaDB has no ORDER BY, so ordering has to happen here — and it has
        to happen over the WHOLE collection. Fetching a truncated page first
        and sorting that (what this did before) returns whatever rows Chroma
        happened to hand back, which is not the newest ones once the collection
        outgrows the page.
        """
        excluded = set(exclude_sources)
        try:
            results = self._collection.get()
        except Exception:
            return []

        episodes: list[dict[str, Any]] = []
        if results and results["ids"]:
            metadatas = results.get("metadatas") or []
            documents = results.get("documents") or []
            for i, doc_id in enumerate(results["ids"]):
                meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
                if meta.get("source", "") in excluded:
                    continue
                episodes.append({
                    "id": doc_id,
                    "content": documents[i] if i < len(documents) else "",
                    "timestamp": meta.get("timestamp", 0),
                    "emotion_tag": meta.get("emotion_tag", ""),
                    "emotional_valence": meta.get("emotional_valence", 0),
                    "emotional_arousal": meta.get("emotional_arousal", 0),
                    "importance": meta.get("importance", 0),
                    "source": meta.get("source", ""),
                })
        return episodes

    async def update_importance(self, episode_id: str, new_importance: float) -> None:
        """Update the importance score of an episode.

        Args:
            episode_id: The episode ID.
            new_importance: New importance value (0.0-1.0).
        """
        try:
            results = self._collection.get(ids=[episode_id])
            if results and results["ids"]:
                meta = results["metadatas"][0] if results["metadatas"] else {}
                meta["importance"] = max(0.0, min(1.0, new_importance))
                self._collection.update(ids=[episode_id], metadatas=[meta])
        except Exception:
            pass

    async def delete(self, episode_id: str) -> bool:
        """Delete an episode from memory.

        Args:
            episode_id: The episode ID to delete.

        Returns:
            True if deleted, False if not found.
        """
        try:
            self._collection.delete(ids=[episode_id])
            return True
        except Exception:
            return False

    async def count(self) -> int:
        """Get the total number of stored episodes."""
        return self._collection.count()

    async def get_all_ids(self) -> list[str]:
        """Get all episode IDs."""
        try:
            results = self._collection.get()
            return results["ids"] if results and results["ids"] else []
        except Exception:
            return []

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of episodic memory state."""
        count = self._collection.count()
        return {
            "total_episodes": count,
            "db_path": self._db_path,
        }
