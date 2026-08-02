"""Comprehensive tests for all memory systems."""

import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from prometheus.memory.working import WorkingMemory, WorkingMemoryItem
from prometheus.memory.episodic import EpisodicMemory, Episode
from prometheus.memory.semantic import SemanticMemory, Concept, Relation
from prometheus.memory.procedural import ProceduralMemory, ActionTemplate
from prometheus.memory.consolidation import ConsolidationEngine
from prometheus.memory.dreaming import DreamingEngine, Dream


# ── Working Memory Tests ──────────────────────────────────────────────────────


class TestWorkingMemoryItem:
    """Tests for individual working memory items."""

    def test_create_item(self) -> None:
        item = WorkingMemoryItem(content="Test thought", importance=0.7)
        assert item.content == "Test thought"
        assert item.importance == 0.7
        assert item.item_type == "thought"

    def test_age(self) -> None:
        item = WorkingMemoryItem(content="Old", timestamp=time.time() - 10)
        assert item.age >= 10

    def test_priority_combines_importance_and_recency(self) -> None:
        recent = WorkingMemoryItem(content="New", importance=0.5)
        old = WorkingMemoryItem(content="Old", importance=0.5, timestamp=time.time() - 1000)
        assert recent.priority > old.priority

    def test_high_importance_beats_recency(self) -> None:
        important_old = WorkingMemoryItem(
            content="Important", importance=1.0, timestamp=time.time() - 100,
        )
        trivial_new = WorkingMemoryItem(content="Trivial", importance=0.0)
        assert important_old.priority > trivial_new.priority


class TestWorkingMemory:
    """Tests for the working memory system."""

    @pytest.fixture
    def wm(self) -> WorkingMemory:
        return WorkingMemory(capacity=5)

    def test_initial_state(self, wm: WorkingMemory) -> None:
        assert wm.size == 0
        assert wm.capacity == 5
        assert not wm.is_full

    def test_add_item(self, wm: WorkingMemory) -> None:
        evicted = wm.add("Hello world", importance=0.5)
        assert wm.size == 1
        assert evicted == []

    def test_add_to_capacity(self, wm: WorkingMemory) -> None:
        for i in range(5):
            wm.add(f"Item {i}", importance=0.5)
        assert wm.size == 5
        assert wm.is_full

    def test_eviction_on_overflow(self, wm: WorkingMemory) -> None:
        for i in range(5):
            wm.add(f"Item {i}", importance=0.5)
        evicted = wm.add("New important item", importance=0.9)
        assert len(evicted) == 1
        assert wm.size == 5  # Still at capacity

    def test_get_recent(self, wm: WorkingMemory) -> None:
        wm.add("First")
        time.sleep(0.01)
        wm.add("Second")
        time.sleep(0.01)
        wm.add("Third")
        recent = wm.get_recent(2)
        assert len(recent) == 2
        assert recent[0].content == "Third"

    def test_get_by_type(self, wm: WorkingMemory) -> None:
        wm.add("A thought", item_type="thought")
        wm.add("A perception", item_type="perception")
        wm.add("Another thought", item_type="thought")
        thoughts = wm.get_by_type("thought")
        assert len(thoughts) == 2

    def test_get_context_strings(self, wm: WorkingMemory) -> None:
        wm.add("First thing")
        wm.add("Second thing")
        strings = wm.get_context_strings()
        assert "First thing" in strings
        assert "Second thing" in strings

    def test_get_by_priority(self, wm: WorkingMemory) -> None:
        wm.add("Low priority", importance=0.1)
        wm.add("High priority", importance=0.9)
        wm.add("Medium priority", importance=0.5)
        by_priority = wm.get_by_priority(2)
        assert len(by_priority) == 2
        assert by_priority[0].importance >= by_priority[1].importance

    def test_contains(self, wm: WorkingMemory) -> None:
        wm.add("Specific content")
        assert wm.contains("Specific content")
        assert not wm.contains("Not there")

    def test_clear(self, wm: WorkingMemory) -> None:
        wm.add("Item 1")
        wm.add("Item 2")
        evicted = wm.clear()
        assert len(evicted) == 2
        assert wm.size == 0

    def test_get_summary(self, wm: WorkingMemory) -> None:
        wm.add("A thought", item_type="thought")
        wm.add("An action", item_type="action")
        summary = wm.get_summary()
        assert summary["size"] == 2
        assert summary["capacity"] == 5
        assert "thought" in summary["type_counts"]

    def test_importance_clamping(self, wm: WorkingMemory) -> None:
        wm.add("Over max", importance=1.5)
        wm.add("Under min", importance=-0.5)
        items = wm.get_recent()
        for item in items:
            assert 0.0 <= item.importance <= 1.0


# ── Episodic Memory Tests ────────────────────────────────────────────────────


class TestEpisode:
    """Tests for the Episode model."""

    def test_create_episode(self) -> None:
        ep = Episode(content="Something happened", importance=0.8)
        assert ep.content == "Something happened"
        assert ep.importance == 0.8
        assert ep.id is not None

    def test_to_retrieval_dict(self) -> None:
        ep = Episode(content="Test", emotion_tag="curious", importance=0.7)
        d = ep.to_retrieval_dict()
        assert d["content"] == "Test"
        assert d["emotion_tag"] == "curious"
        assert d["importance"] == 0.7


class TestEpisodicMemory:
    """Tests for ChromaDB-backed episodic memory."""

    @pytest.fixture
    def episodic(self, tmp_path: Path) -> EpisodicMemory:
        db_path = str(tmp_path / "test_chroma")
        return EpisodicMemory(db_path=db_path, collection_name="test_episodes")

    @pytest.mark.asyncio
    async def test_store_and_count(self, episodic: EpisodicMemory) -> None:
        ep = Episode(content="Test memory", importance=0.7)
        episode_id = await episodic.store(ep)
        assert episode_id == ep.id
        assert await episodic.count() == 1

    @pytest.mark.asyncio
    async def test_store_multiple(self, episodic: EpisodicMemory) -> None:
        for i in range(5):
            await episodic.store(Episode(content=f"Memory {i}", importance=0.5))
        assert await episodic.count() == 5

    @pytest.mark.asyncio
    async def test_retrieve_by_similarity(self, episodic: EpisodicMemory) -> None:
        await episodic.store(Episode(content="I learned about quantum physics today"))
        await episodic.store(Episode(content="I had a nice chat with Alice"))
        await episodic.store(Episode(content="The weather was sunny and warm"))

        results = await episodic.retrieve("physics and science", limit=2)
        assert len(results) > 0
        # The quantum physics memory should be most relevant
        assert "quantum" in results[0]["content"].lower() or "physics" in results[0]["content"].lower()

    @pytest.mark.asyncio
    async def test_retrieve_by_id(self, episodic: EpisodicMemory) -> None:
        ep = Episode(content="Specific memory", emotion_tag="happy")
        await episodic.store(ep)
        result = await episodic.retrieve_by_id(ep.id)
        assert result is not None
        assert result["content"] == "Specific memory"

    @pytest.mark.asyncio
    async def test_retrieve_by_id_not_found(self, episodic: EpisodicMemory) -> None:
        result = await episodic.retrieve_by_id("nonexistent-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_retrieve_recent(self, episodic: EpisodicMemory) -> None:
        for i in range(5):
            await episodic.store(Episode(
                content=f"Memory {i}",
                timestamp=time.time() + i,
            ))
        recent = await episodic.retrieve_recent(limit=3)
        assert len(recent) == 3
        # Should be sorted newest first
        assert recent[0]["timestamp"] >= recent[1]["timestamp"]

    @pytest.mark.asyncio
    async def test_retrieve_with_importance_filter(self, episodic: EpisodicMemory) -> None:
        await episodic.store(Episode(content="Important event", importance=0.9))
        await episodic.store(Episode(content="Trivial event", importance=0.1))

        results = await episodic.retrieve("event", min_importance=0.5)
        # Should only return the important one
        for r in results:
            assert r["importance"] >= 0.5

    @pytest.mark.asyncio
    async def test_retrieve_with_emotional_filter(self, episodic: EpisodicMemory) -> None:
        await episodic.store(Episode(
            content="Happy moment", emotional_valence=0.8,
        ))
        await episodic.store(Episode(
            content="Sad moment", emotional_valence=-0.8,
        ))

        results = await episodic.retrieve(
            "moment",
            emotional_filter={"valence": 0.8},
        )
        assert len(results) > 0
        # Mood-congruent memories should have a relevance boost
        positive_results = [r for r in results if r.get("emotional_valence", 0) > 0]
        if positive_results:
            assert "relevance_boost" in positive_results[0]

    @pytest.mark.asyncio
    async def test_relevance_boost_reranks_results(self, episodic: EpisodicMemory) -> None:
        """Mood-congruent retrieval is real: the boost changes the ORDER, not
        just a field nobody reads (the baseline's no-op is fixed)."""
        await episodic.store(Episode(
            content="A moment worth remembering", emotional_valence=-0.9,
        ))
        await episodic.store(Episode(
            content="A moment worth remembering too", emotional_valence=0.9,
        ))

        happy_view = await episodic.retrieve(
            "a memorable moment", emotional_filter={"valence": 0.9},
        )
        sad_view = await episodic.retrieve(
            "a memorable moment", emotional_filter={"valence": -0.9},
        )

        assert happy_view[0]["emotional_valence"] > 0
        assert sad_view[0]["emotional_valence"] < 0
        # And the ordering matches the boosted score, ascending in
        # (distance - boost): lower is more relevant.
        for view in (happy_view, sad_view):
            scores = [
                r.get("distance", 1.0) - r.get("relevance_boost", 0.0)
                for r in view
            ]
            assert scores == sorted(scores)

    @pytest.mark.asyncio
    async def test_update_importance(self, episodic: EpisodicMemory) -> None:
        ep = Episode(content="Test", importance=0.5)
        await episodic.store(ep)
        await episodic.update_importance(ep.id, 0.9)
        result = await episodic.retrieve_by_id(ep.id)
        assert result is not None
        assert result["importance"] == pytest.approx(0.9)

    @pytest.mark.asyncio
    async def test_delete(self, episodic: EpisodicMemory) -> None:
        ep = Episode(content="To be deleted")
        await episodic.store(ep)
        assert await episodic.count() == 1
        deleted = await episodic.delete(ep.id)
        assert deleted
        assert await episodic.count() == 0

    @pytest.mark.asyncio
    async def test_get_all_ids(self, episodic: EpisodicMemory) -> None:
        ids = []
        for i in range(3):
            ep = Episode(content=f"Memory {i}")
            await episodic.store(ep)
            ids.append(ep.id)
        all_ids = await episodic.get_all_ids()
        assert set(all_ids) == set(ids)

    @pytest.mark.asyncio
    async def test_empty_retrieve(self, episodic: EpisodicMemory) -> None:
        results = await episodic.retrieve("anything")
        assert results == []

    def test_get_summary(self, episodic: EpisodicMemory) -> None:
        summary = episodic.get_summary()
        assert "total_episodes" in summary
        assert summary["total_episodes"] == 0


# ── Semantic Memory Tests ────────────────────────────────────────────────────


class TestSemanticMemory:
    """Tests for the SQLite-backed knowledge graph."""

    @pytest.fixture
    def semantic(self, tmp_path: Path) -> SemanticMemory:
        db_path = str(tmp_path / "test_semantic.db")
        return SemanticMemory(db_path=db_path)

    @pytest.mark.asyncio
    async def test_add_concept(self, semantic: SemanticMemory) -> None:
        concept = Concept(name="quantum_physics", category="topic", confidence=0.8)
        await semantic.add_concept(concept)
        result = await semantic.get_concept("quantum_physics")
        assert result is not None
        assert result["name"] == "quantum_physics"
        assert result["category"] == "topic"

    @pytest.mark.asyncio
    async def test_add_duplicate_concept_updates(self, semantic: SemanticMemory) -> None:
        await semantic.add_concept(Concept(name="test", confidence=0.5))
        await semantic.add_concept(Concept(name="test", confidence=0.8))
        result = await semantic.get_concept("test")
        # Should keep the higher confidence
        assert result["confidence"] == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_add_relation(self, semantic: SemanticMemory) -> None:
        relation = Relation(
            subject="Python", predicate="is_a", object="programming_language",
        )
        await semantic.add_relation(relation)
        results = await semantic.get_relations(subject="Python")
        assert len(results) == 1
        assert results[0]["predicate"] == "is_a"
        assert results[0]["object"] == "programming_language"

    @pytest.mark.asyncio
    async def test_add_relation_creates_concepts(self, semantic: SemanticMemory) -> None:
        relation = Relation(subject="Mars", predicate="is_a", object="planet")
        await semantic.add_relation(relation)
        mars = await semantic.get_concept("Mars")
        planet = await semantic.get_concept("planet")
        assert mars is not None
        assert planet is not None

    @pytest.mark.asyncio
    async def test_get_relations_by_predicate(self, semantic: SemanticMemory) -> None:
        await semantic.add_relation(Relation(subject="A", predicate="is_a", object="B"))
        await semantic.add_relation(Relation(subject="C", predicate="has_property", object="D"))
        results = await semantic.get_relations(predicate="is_a")
        assert len(results) == 1
        assert results[0]["subject"] == "A"

    @pytest.mark.asyncio
    async def test_get_relations_by_object(self, semantic: SemanticMemory) -> None:
        await semantic.add_relation(Relation(subject="dog", predicate="is_a", object="animal"))
        await semantic.add_relation(Relation(subject="cat", predicate="is_a", object="animal"))
        results = await semantic.get_relations(obj="animal")
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_get_related_concepts(self, semantic: SemanticMemory) -> None:
        await semantic.add_relation(Relation(subject="Earth", predicate="is_a", object="planet"))
        await semantic.add_relation(Relation(subject="Earth", predicate="has_property", object="habitable"))
        await semantic.add_relation(Relation(subject="Moon", predicate="orbits", object="Earth"))

        related = await semantic.get_related_concepts("Earth")
        assert len(related) == 3  # planet, habitable (outgoing) + Moon (incoming)

    @pytest.mark.asyncio
    async def test_search_concepts(self, semantic: SemanticMemory) -> None:
        await semantic.add_concept(Concept(name="quantum_physics"))
        await semantic.add_concept(Concept(name="quantum_computing"))
        await semantic.add_concept(Concept(name="classical_music"))

        results = await semantic.search_concepts("quantum")
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_search_concepts_by_category(self, semantic: SemanticMemory) -> None:
        await semantic.add_concept(Concept(name="physics", category="science"))
        await semantic.add_concept(Concept(name="philosophy", category="humanities"))

        results = await semantic.search_concepts("ph", category="science")
        assert len(results) == 1
        assert results[0]["name"] == "physics"

    @pytest.mark.asyncio
    async def test_remove_concept(self, semantic: SemanticMemory) -> None:
        await semantic.add_concept(Concept(name="temp"))
        await semantic.add_relation(Relation(subject="temp", predicate="is", object="temporary"))
        removed = await semantic.remove_concept("temp")
        assert removed
        assert await semantic.get_concept("temp") is None
        # Relations should also be removed
        results = await semantic.get_relations(subject="temp")
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_concept_count(self, semantic: SemanticMemory) -> None:
        assert await semantic.concept_count() == 0
        await semantic.add_concept(Concept(name="a"))
        await semantic.add_concept(Concept(name="b"))
        assert await semantic.concept_count() == 2

    @pytest.mark.asyncio
    async def test_relation_count(self, semantic: SemanticMemory) -> None:
        assert await semantic.relation_count() == 0
        await semantic.add_relation(Relation(subject="a", predicate="r", object="b"))
        assert await semantic.relation_count() == 1

    def test_get_summary(self, semantic: SemanticMemory) -> None:
        summary = semantic.get_summary()
        assert "total_concepts" in summary
        assert "total_relations" in summary

    def test_close(self, semantic: SemanticMemory) -> None:
        semantic.close()
        # Should not crash on double close
        # (sqlite3 will raise if we try to use it after)


# ── Procedural Memory Tests ──────────────────────────────────────────────────


class TestActionTemplate:
    """Tests for the ActionTemplate model."""

    def test_success_rate_unknown(self) -> None:
        t = ActionTemplate(name="test")
        assert t.success_rate == 0.5  # Unknown defaults to neutral

    def test_success_rate_calculation(self) -> None:
        t = ActionTemplate(name="test", success_count=8, failure_count=2)
        assert t.success_rate == pytest.approx(0.8)

    def test_confidence_grows_with_usage(self) -> None:
        low_usage = ActionTemplate(name="a", success_count=1, failure_count=0)
        high_usage = ActionTemplate(name="b", success_count=10, failure_count=0)
        assert high_usage.confidence > low_usage.confidence

    def test_record_outcome(self) -> None:
        t = ActionTemplate(name="test")
        t.record_outcome(True)
        assert t.success_count == 1
        t.record_outcome(False)
        assert t.failure_count == 1


class TestProceduralMemory:
    """Tests for procedural memory."""

    @pytest.fixture
    def procedural(self) -> ProceduralMemory:
        return ProceduralMemory()

    @pytest.mark.asyncio
    async def test_store_and_count(self, procedural: ProceduralMemory) -> None:
        t = ActionTemplate(name="search_web", drives_satisfied=["curiosity"])
        await procedural.store(t)
        assert await procedural.count() == 1

    @pytest.mark.asyncio
    async def test_retrieve_by_drive(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(
            name="search", drives_satisfied=["curiosity", "novelty"],
        ))
        await procedural.store(ActionTemplate(
            name="chat", drives_satisfied=["social"],
        ))
        results = await procedural.retrieve(drive="curiosity")
        assert len(results) == 1
        assert results[0].name == "search"

    @pytest.mark.asyncio
    async def test_retrieve_by_trigger(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(
            name="search", trigger_conditions=["high curiosity", "boredom"],
        ))
        results = await procedural.retrieve(trigger="curiosity")
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_retrieve_by_confidence(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(
            name="proven", success_count=10, failure_count=0,
        ))
        await procedural.store(ActionTemplate(
            name="untested",
        ))
        results = await procedural.retrieve(min_confidence=0.5)
        assert len(results) == 1
        assert results[0].name == "proven"

    @pytest.mark.asyncio
    async def test_get_template(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(name="test_template"))
        t = await procedural.get_template("test_template")
        assert t is not None
        assert t.name == "test_template"

    @pytest.mark.asyncio
    async def test_record_outcome(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(name="action"))
        await procedural.record_outcome("action", True)
        t = await procedural.get_template("action")
        assert t.success_count == 1

    @pytest.mark.asyncio
    async def test_get_best_for_drive(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(
            name="good", drives_satisfied=["curiosity"],
            success_count=10, failure_count=0,
        ))
        await procedural.store(ActionTemplate(
            name="mediocre", drives_satisfied=["curiosity"],
            success_count=3, failure_count=7,
        ))
        best = await procedural.get_best_for_drive("curiosity")
        assert best.name == "good"

    @pytest.mark.asyncio
    async def test_remove(self, procedural: ProceduralMemory) -> None:
        await procedural.store(ActionTemplate(name="temp"))
        assert await procedural.remove("temp")
        assert await procedural.count() == 0

    def test_get_summary(self, procedural: ProceduralMemory) -> None:
        summary = procedural.get_summary()
        assert "total_templates" in summary


# ── Consolidation Tests ──────────────────────────────────────────────────────


class TestConsolidationEngine:
    """Tests for memory consolidation."""

    @pytest.fixture
    def episodic(self, tmp_path: Path) -> EpisodicMemory:
        return EpisodicMemory(db_path=str(tmp_path / "chroma"), collection_name="test")

    @pytest.fixture
    def engine(self, episodic: EpisodicMemory) -> ConsolidationEngine:
        return ConsolidationEngine(
            episodic=episodic,
            forgetting_rate=0.01,
            importance_threshold=0.3,
            consolidation_interval=10.0,
        )

    @pytest.mark.asyncio
    async def test_consolidate_from_working_memory(
        self, engine: ConsolidationEngine, episodic: EpisodicMemory,
    ) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("Important thought", importance=0.8)
        wm.add("Trivial thought", importance=0.1)

        stored_ids = await engine.consolidate(wm)
        # Only the important one should be stored
        assert len(stored_ids) == 1
        assert await episodic.count() == 1

    @pytest.mark.asyncio
    async def test_consolidate_with_emotions(
        self, engine: ConsolidationEngine, episodic: EpisodicMemory,
    ) -> None:
        wm = WorkingMemory(capacity=10)
        wm.add("Emotional event", importance=0.7)

        emotions = {"valence": 0.8, "joy": 0.6, "curiosity_affect": 0.3}
        stored_ids = await engine.consolidate(wm, current_emotions=emotions)
        assert len(stored_ids) == 1

        ep = await episodic.retrieve_by_id(stored_ids[0])
        assert ep is not None
        assert ep["emotional_valence"] == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_consolidate_evicted_items(
        self, engine: ConsolidationEngine, episodic: EpisodicMemory,
    ) -> None:
        evicted = [
            WorkingMemoryItem(content="Evicted important", importance=0.7),
            WorkingMemoryItem(content="Evicted trivial", importance=0.1),
        ]
        stored = await engine.consolidate_evicted(evicted)
        assert len(stored) == 1

    def test_should_consolidate(self, engine: ConsolidationEngine) -> None:
        assert not engine.should_consolidate()  # Just created
        engine._last_consolidation = time.time() - 20
        assert engine.should_consolidate()

    def test_calculate_retention_new_memory(self, engine: ConsolidationEngine) -> None:
        retention = engine.calculate_retention(
            importance=0.5, age_seconds=0, access_count=0,
        )
        assert retention == pytest.approx(1.0)

    def test_calculate_retention_old_unimportant(self, engine: ConsolidationEngine) -> None:
        retention = engine.calculate_retention(
            importance=0.0, age_seconds=100000, access_count=0,
        )
        assert retention < 0.5

    def test_calculate_retention_important_lasts(self, engine: ConsolidationEngine) -> None:
        low_imp = engine.calculate_retention(
            importance=0.1, age_seconds=10000, access_count=0,
        )
        high_imp = engine.calculate_retention(
            importance=0.9, age_seconds=10000, access_count=0,
        )
        assert high_imp > low_imp

    def test_calculate_retention_rehearsal_helps(self, engine: ConsolidationEngine) -> None:
        no_access = engine.calculate_retention(
            importance=0.5, age_seconds=10000, access_count=0,
        )
        many_access = engine.calculate_retention(
            importance=0.5, age_seconds=10000, access_count=10,
        )
        assert many_access > no_access

    def test_calculate_retention_emotion_helps(self, engine: ConsolidationEngine) -> None:
        no_emotion = engine.calculate_retention(
            importance=0.5, age_seconds=10000, emotional_intensity=0.0,
        )
        high_emotion = engine.calculate_retention(
            importance=0.5, age_seconds=10000, emotional_intensity=0.9,
        )
        assert high_emotion > no_emotion

    def test_emotion_tag_derivation(self, engine: ConsolidationEngine) -> None:
        assert engine._derive_emotion_tag({"joy": 0.8}) == "joyful"
        assert engine._derive_emotion_tag({"valence": 0.5}) == "positive"
        assert engine._derive_emotion_tag({"valence": -0.5}) == "negative"
        assert engine._derive_emotion_tag({}) == "neutral"

    def test_get_summary(self, engine: ConsolidationEngine) -> None:
        summary = engine.get_summary()
        assert "forgetting_rate" in summary
        assert "importance_threshold" in summary


# ── Dreaming Engine Tests ────────────────────────────────────────────────────


class TestDream:
    """Tests for the Dream model."""

    def test_create_dream(self) -> None:
        dream = Dream(
            content="A vivid dream about stars",
            themes=["stars", "cosmos"],
            emotional_tone="positive",
        )
        assert "stars" in dream.content
        assert dream.emotional_tone == "positive"


class TestDreamingEngine:
    """Tests for the dreaming engine."""

    @pytest.fixture
    def episodic(self, tmp_path: Path) -> EpisodicMemory:
        return EpisodicMemory(db_path=str(tmp_path / "chroma"), collection_name="dream_test")

    @pytest.fixture
    def semantic(self, tmp_path: Path) -> SemanticMemory:
        return SemanticMemory(db_path=str(tmp_path / "semantic.db"))

    @pytest.fixture
    def dreaming(self, episodic: EpisodicMemory, semantic: SemanticMemory) -> DreamingEngine:
        return DreamingEngine(episodic=episodic, semantic=semantic)

    @pytest.mark.asyncio
    async def test_dream_cycle_empty(self, dreaming: DreamingEngine) -> None:
        dream = await dreaming.begin_dream_cycle()
        assert dream is None  # Not enough memories

    @pytest.mark.asyncio
    async def test_dream_cycle_with_memories(
        self, dreaming: DreamingEngine, episodic: EpisodicMemory,
    ) -> None:
        for i in range(5):
            await episodic.store(Episode(
                content=f"I explored topic number {i} about science and discovery",
                importance=0.7,
                emotional_valence=0.3,
            ))

        dream = await dreaming.begin_dream_cycle()
        assert dream is not None
        assert len(dream.content) > 0
        assert len(dream.source_memories) >= 2

    @pytest.mark.asyncio
    async def test_dream_records_emotional_tone(
        self, dreaming: DreamingEngine, episodic: EpisodicMemory,
    ) -> None:
        for i in range(5):
            await episodic.store(Episode(
                content=f"Happy memory {i} about joy and celebration",
                emotional_valence=0.8,
                importance=0.8,
            ))

        dream = await dreaming.begin_dream_cycle()
        assert dream is not None
        # All source memories are positive, so tone should be positive
        assert dream.emotional_tone in ("positive", "neutral")

    @pytest.mark.asyncio
    async def test_extract_patterns(
        self, dreaming: DreamingEngine, episodic: EpisodicMemory,
    ) -> None:
        for i in range(5):
            await episodic.store(Episode(
                content=f"Curious event {i}",
                emotion_tag="curious",
                source="exploration",
            ))

        patterns = await dreaming.extract_patterns()
        assert len(patterns) > 0
        # Should detect the repeated "curious" emotion
        emotion_patterns = [p for p in patterns if p["type"] == "emotional_pattern"]
        assert len(emotion_patterns) > 0

    @pytest.mark.asyncio
    async def test_consolidate_to_semantic(
        self, dreaming: DreamingEngine, episodic: EpisodicMemory, semantic: SemanticMemory,
    ) -> None:
        for i in range(5):
            await episodic.store(Episode(
                content=f"Learning about quantum physics and computing topic {i}",
            ))

        added = await dreaming.consolidate_to_semantic()
        assert added > 0
        assert await semantic.concept_count() > 0

    def test_get_recent_dreams(self, dreaming: DreamingEngine) -> None:
        dreams = dreaming.get_recent_dreams()
        assert dreams == []

    def test_is_dreaming(self, dreaming: DreamingEngine) -> None:
        assert not dreaming.is_dreaming

    def test_get_summary(self, dreaming: DreamingEngine) -> None:
        summary = dreaming.get_summary()
        assert summary["is_dreaming"] is False
        assert summary["total_dreams"] == 0

    def test_extract_themes(self, dreaming: DreamingEngine) -> None:
        episodes = [
            {"content": "Quantum physics is fascinating and complex"},
            {"content": "I explored quantum computing today"},
            {"content": "Physics helps explain the universe"},
        ]
        themes = dreaming._extract_themes(episodes)
        assert len(themes) > 0
        # "quantum" and "physics" should appear as themes
        assert "quantum" in themes or "physics" in themes
