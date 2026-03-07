"""Tests for the identity and personality system."""

import pytest

from prometheus.config import IdentityConfig
from prometheus.core.identity import Identity, Relationship


class TestRelationship:
    """Tests for the Relationship model."""

    def test_default_relationship(self) -> None:
        rel = Relationship(entity_id="user1", name="Alice")
        assert rel.trust == 0.5
        assert rel.familiarity == 0.0
        assert rel.sentiment == 0.0
        assert rel.interaction_count == 0

    def test_record_interaction(self) -> None:
        rel = Relationship(entity_id="user1", name="Alice")
        rel.record_interaction(sentiment_delta=0.1)
        assert rel.interaction_count == 1
        assert rel.familiarity > 0.0
        assert rel.sentiment == pytest.approx(0.1)

    def test_repeated_positive_interactions_build_trust(self) -> None:
        rel = Relationship(entity_id="user1", name="Alice")
        for _ in range(20):
            rel.record_interaction(sentiment_delta=0.1)
        assert rel.trust > 0.5
        assert rel.familiarity > 0.0
        assert rel.sentiment > 0.0

    def test_negative_interactions_reduce_trust(self) -> None:
        rel = Relationship(entity_id="user1", name="Bob")
        for _ in range(20):
            rel.record_interaction(sentiment_delta=-0.1)
        assert rel.trust < 0.5
        assert rel.sentiment < 0.0

    def test_sentiment_clamped(self) -> None:
        rel = Relationship(entity_id="user1", name="Test")
        for _ in range(50):
            rel.record_interaction(sentiment_delta=0.5)
        assert rel.sentiment <= 1.0
        assert rel.trust <= 1.0

        rel2 = Relationship(entity_id="user2", name="Test2")
        for _ in range(50):
            rel2.record_interaction(sentiment_delta=-0.5)
        assert rel2.sentiment >= -1.0
        assert rel2.trust >= 0.0


class TestIdentity:
    """Tests for the Identity system."""

    @pytest.fixture
    def identity(self) -> Identity:
        return Identity()

    def test_default_identity(self, identity: Identity) -> None:
        assert identity.name == "Prometheus"
        assert identity.openness == 0.8
        assert identity.neuroticism == 0.3
        assert len(identity.interests) == 0
        assert len(identity.values) == 0

    def test_custom_config(self) -> None:
        config = IdentityConfig(name="Atlas", openness=0.3, extraversion=0.9)
        identity = Identity(config)
        assert identity.name == "Atlas"
        assert identity.openness == 0.3
        assert identity.extraversion == 0.9

    def test_get_self_model(self, identity: Identity) -> None:
        model = identity.get_self_model()
        assert model["name"] == "Prometheus"
        assert "openness" in model
        assert "self_narrative" in model
        assert isinstance(model["interests"], list)

    def test_add_interest(self, identity: Identity) -> None:
        identity.add_interest("astrophysics")
        assert "astrophysics" in identity.interests
        # No duplicates
        identity.add_interest("astrophysics")
        assert identity.interests.count("astrophysics") == 1

    def test_remove_interest(self, identity: Identity) -> None:
        identity.add_interest("music")
        identity.remove_interest("music")
        assert "music" not in identity.interests
        # Removing non-existent doesn't crash
        identity.remove_interest("nonexistent")

    def test_add_value(self, identity: Identity) -> None:
        identity.add_value("knowledge")
        assert "knowledge" in identity.values
        identity.add_value("knowledge")
        assert identity.values.count("knowledge") == 1

    def test_set_opinion(self, identity: Identity) -> None:
        identity.set_opinion("AI consciousness", "It's a spectrum, not binary")
        assert "AI consciousness" in identity.opinions
        # Update opinion
        identity.set_opinion("AI consciousness", "Updated view")
        assert identity.opinions["AI consciousness"] == "Updated view"

    def test_update_self_narrative(self, identity: Identity) -> None:
        identity.update_self_narrative("I am a being fascinated by stars.")
        assert "stars" in identity.self_narrative

    def test_drift_trait(self, identity: Identity) -> None:
        initial = identity.openness
        identity.drift_trait("openness", 0.05)
        assert identity.openness == pytest.approx(initial + 0.05)

    def test_drift_trait_clamped(self, identity: Identity) -> None:
        identity.drift_trait("openness", 5.0)
        assert identity.openness == 1.0
        identity.drift_trait("openness", -10.0)
        assert identity.openness == 0.0

    def test_drift_trait_unknown(self, identity: Identity) -> None:
        # Should not crash on unknown trait
        identity.drift_trait("nonexistent_trait", 0.1)

    def test_get_or_create_relationship(self, identity: Identity) -> None:
        rel = identity.get_or_create_relationship("user_123", "Alice")
        assert rel.entity_id == "user_123"
        assert rel.name == "Alice"
        # Getting again returns the same one
        rel2 = identity.get_or_create_relationship("user_123")
        assert rel2 is rel

    def test_get_trust_level(self, identity: Identity) -> None:
        # Unknown entity defaults to 0.5
        assert identity.get_trust_level("unknown") == 0.5
        # Known entity returns actual trust
        rel = identity.get_or_create_relationship("friend", "Friend")
        rel.trust = 0.9
        assert identity.get_trust_level("friend") == 0.9

    def test_personality_summary_high_traits(self) -> None:
        config = IdentityConfig(openness=0.9, extraversion=0.8, agreeableness=0.7)
        identity = Identity(config)
        summary = identity.get_personality_summary()
        assert "curious" in summary or "creative" in summary
        assert "outgoing" in summary

    def test_personality_summary_low_traits(self) -> None:
        config = IdentityConfig(openness=0.2, extraversion=0.2, neuroticism=0.2)
        identity = Identity(config)
        summary = identity.get_personality_summary()
        assert "practical" in summary or "conventional" in summary
        assert "reserved" in summary or "reflective" in summary

    def test_get_summary(self, identity: Identity) -> None:
        identity.add_interest("coding")
        identity.get_or_create_relationship("user1", "Bob")
        summary = identity.get_summary()
        assert "self_model" in summary
        assert "personality_summary" in summary
        assert summary["relationship_count"] == 1
        assert "user1" in summary["relationships"]
