"""Semantic memory — SQLite-backed knowledge graph.

Stores facts, concepts, and relations as a graph structure.
Supports querying by concept, relation type, and traversal.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Words too short or too generic to be worth matching a concept name against.
_MIN_QUERY_WORD_LEN = 4
_QUERY_STOP_WORDS: frozenset[str] = frozenset({
    "about", "into", "with", "from", "that", "this", "these", "those", "what",
    "when", "where", "which", "will", "would", "could", "should", "have",
    "been", "being", "than", "then", "them", "they", "your", "yours", "some",
    "more", "most", "much", "very", "just", "also", "there", "their", "want",
    "make", "made", "does", "done", "each", "such", "only", "over", "under",
})


def _content_words(text: str) -> list[str]:
    """Lowercased words from free text that are worth a graph lookup."""
    words = re.findall(r"[a-zA-Z][a-zA-Z_'-]*", text.lower())
    return [
        w for w in words
        if len(w) >= _MIN_QUERY_WORD_LEN and w not in _QUERY_STOP_WORDS
    ]


class Concept(BaseModel):
    """A node in the knowledge graph."""

    name: str
    category: str = "general"   # concept, fact, entity, topic
    confidence: float = 0.5     # 0.0-1.0, how certain the entity is
    source: str = ""            # Where this knowledge came from
    created_at: float = Field(default_factory=time.time)
    last_accessed: float = Field(default_factory=time.time)
    access_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Relation(BaseModel):
    """An edge in the knowledge graph."""

    subject: str
    predicate: str              # is_a, has_property, related_to, causes, etc.
    object: str
    confidence: float = 0.5
    source: str = ""
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticMemory:
    """SQLite-backed knowledge graph for facts, concepts, and relations.

    Provides a structured way to store and query factual knowledge,
    relationships between concepts, and learned associations.
    """

    def __init__(self, db_path: str = "data/semantic.db") -> None:
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False, for the same reason the goal store does it:
        # the background mind owns all writes on the event-loop thread, but API
        # handlers (and their test clients) read from a worker thread.
        # sqlite3's default serialized mode covers that. Without this, every
        # read of the knowledge graph through the API raises ProgrammingError.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize the database schema."""
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS concepts (
                name TEXT PRIMARY KEY,
                category TEXT DEFAULT 'general',
                confidence REAL DEFAULT 0.5,
                source TEXT DEFAULT '',
                created_at REAL,
                last_accessed REAL,
                access_count INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                source TEXT DEFAULT '',
                created_at REAL,
                UNIQUE(subject, predicate, object)
            );

            CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject);
            CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object);
            CREATE INDEX IF NOT EXISTS idx_relations_predicate ON relations(predicate);
            CREATE INDEX IF NOT EXISTS idx_concepts_category ON concepts(category);
        """)
        self._conn.commit()

    async def add_concept(self, concept: Concept) -> None:
        """Add or update a concept in the knowledge graph.

        Args:
            concept: The concept to add.
        """
        self._conn.execute(
            """INSERT INTO concepts (name, category, confidence, source, created_at, last_accessed, access_count)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                   confidence = MAX(confidence, excluded.confidence),
                   last_accessed = excluded.last_accessed,
                   access_count = access_count + 1""",
            (concept.name, concept.category, concept.confidence, concept.source,
             concept.created_at, concept.last_accessed, concept.access_count),
        )
        self._conn.commit()

    async def add_relation(self, relation: Relation) -> None:
        """Add a relation between two concepts.

        Automatically creates concepts if they don't exist.

        Args:
            relation: The relation to add.
        """
        # Ensure both concepts exist
        for name in (relation.subject, relation.object):
            self._conn.execute(
                """INSERT OR IGNORE INTO concepts (name, category, confidence, source, created_at, last_accessed)
                   VALUES (?, 'general', 0.5, ?, ?, ?)""",
                (name, relation.source, time.time(), time.time()),
            )

        self._conn.execute(
            """INSERT INTO relations (subject, predicate, object, confidence, source, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(subject, predicate, object) DO UPDATE SET
                   confidence = MAX(confidence, excluded.confidence)""",
            (relation.subject, relation.predicate, relation.object,
             relation.confidence, relation.source, relation.created_at),
        )
        self._conn.commit()

    async def get_concept(self, name: str) -> dict[str, Any] | None:
        """Get a concept by name.

        Args:
            name: The concept name.

        Returns:
            Concept dictionary or None.
        """
        row = self._conn.execute(
            "SELECT * FROM concepts WHERE name = ?", (name,)
        ).fetchone()

        if row:
            # Update access tracking
            self._conn.execute(
                """UPDATE concepts SET last_accessed = ?, access_count = access_count + 1
                   WHERE name = ?""",
                (time.time(), name),
            )
            self._conn.commit()
            return dict(row)
        return None

    async def get_relations(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        obj: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query relations by subject, predicate, and/or object.

        Args:
            subject: Filter by subject concept.
            predicate: Filter by relation type.
            obj: Filter by object concept.

        Returns:
            List of matching relation dictionaries.
        """
        conditions = []
        params: list[Any] = []

        if subject is not None:
            conditions.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            conditions.append("predicate = ?")
            params.append(predicate)
        if obj is not None:
            conditions.append("object = ?")
            params.append(obj)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        rows = self._conn.execute(
            f"SELECT * FROM relations WHERE {where_clause} ORDER BY confidence DESC",
            params,
        ).fetchall()

        return [dict(row) for row in rows]

    async def get_related_concepts(self, concept_name: str) -> list[dict[str, Any]]:
        """Get all concepts related to a given concept.

        Returns concepts connected by any relation (as subject or object).

        Args:
            concept_name: The concept to find relations for.

        Returns:
            List of related concept dictionaries with relation info.
        """
        rows = self._conn.execute(
            """SELECT r.predicate, r.object as related, r.confidence, 'outgoing' as direction
               FROM relations r WHERE r.subject = ?
               UNION ALL
               SELECT r.predicate, r.subject as related, r.confidence, 'incoming' as direction
               FROM relations r WHERE r.object = ?
               ORDER BY confidence DESC""",
            (concept_name, concept_name),
        ).fetchall()

        return [dict(row) for row in rows]

    async def search_concepts(
        self,
        query: str,
        category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search concepts by name (substring match).

        Args:
            query: Search string.
            category: Optional category filter.
            limit: Maximum results.

        Returns:
            List of matching concept dictionaries.
        """
        if category:
            rows = self._conn.execute(
                """SELECT * FROM concepts WHERE name LIKE ? AND category = ?
                   ORDER BY access_count DESC LIMIT ?""",
                (f"%{query}%", category, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """SELECT * FROM concepts WHERE name LIKE ?
                   ORDER BY access_count DESC LIMIT ?""",
                (f"%{query}%", limit),
            ).fetchall()

        return [dict(row) for row in rows]

    async def recall_for_query(
        self,
        query: str,
        concept_limit: int = 6,
        fact_limit: int = 5,
    ) -> dict[str, Any]:
        """Surface graph knowledge relevant to a free-text query.

        This is the read path the knowledge graph never had. The background
        mind writes concepts and relations; this pulls the ones that bear on
        whatever the entity is currently pursuing back into the foreground
        prompt. A write path without a read path is how this subsystem died the
        first time.

        Matching is substring-per-content-word rather than whole-query LIKE:
        goal text is a sentence, concept names are one or two words, so a
        single LIKE over the full query would never match anything.

        Args:
            query: Free text — typically the active goal's title, description
                and open questions.
            concept_limit: Maximum concepts to return.
            fact_limit: Maximum relation facts to return.

        Returns:
            Dict with "concepts" (list of concept dicts) and "facts" (list of
            {subject, predicate, object, confidence}), both possibly empty.
        """
        empty: dict[str, Any] = {"concepts": [], "facts": []}
        if not query.strip() or concept_limit <= 0:
            return empty

        words = set(_content_words(query))
        if not words:
            return empty

        # Rank matched concepts by how often they've been recalled, then by
        # confidence — the graph's own signal of what matters.
        seen: dict[str, dict[str, Any]] = {}
        for word in sorted(words):
            rows = self._conn.execute(
                """SELECT * FROM concepts WHERE name LIKE ?
                   ORDER BY access_count DESC, confidence DESC LIMIT ?""",
                (f"%{word}%", concept_limit),
            ).fetchall()
            for row in rows:
                concept = dict(row)
                seen.setdefault(concept["name"], concept)

        concepts = sorted(
            seen.values(),
            key=lambda c: (c.get("access_count", 0), c.get("confidence", 0.0)),
            reverse=True,
        )[:concept_limit]
        if not concepts or fact_limit <= 0:
            return {"concepts": concepts, "facts": []}

        names = [c["name"] for c in concepts]
        placeholders = ",".join("?" for _ in names)
        rows = self._conn.execute(
            f"""SELECT subject, predicate, object, confidence FROM relations
                WHERE subject IN ({placeholders}) OR object IN ({placeholders})
                ORDER BY confidence DESC LIMIT ?""",
            (*names, *names, fact_limit),
        ).fetchall()

        return {"concepts": concepts, "facts": [dict(row) for row in rows]}

    async def remove_concept(self, name: str) -> bool:
        """Remove a concept and all its relations.

        Args:
            name: The concept name to remove.

        Returns:
            True if removed, False if not found.
        """
        cursor = self._conn.execute("DELETE FROM concepts WHERE name = ?", (name,))
        self._conn.execute(
            "DELETE FROM relations WHERE subject = ? OR object = ?", (name, name),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    async def concept_count(self) -> int:
        """Get total number of concepts."""
        row = self._conn.execute("SELECT COUNT(*) FROM concepts").fetchone()
        return row[0] if row else 0

    async def relation_count(self) -> int:
        """Get total number of relations."""
        row = self._conn.execute("SELECT COUNT(*) FROM relations").fetchone()
        return row[0] if row else 0

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of semantic memory state."""
        concept_count = self._conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        relation_count = self._conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        categories = self._conn.execute(
            "SELECT category, COUNT(*) as count FROM concepts GROUP BY category"
        ).fetchall()

        return {
            "total_concepts": concept_count,
            "total_relations": relation_count,
            "categories": {row["category"]: row["count"] for row in categories},
            "db_path": self._db_path,
        }

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
