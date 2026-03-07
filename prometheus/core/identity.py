"""Identity and personality system.

Identity isn't a static prompt — it's an evolving self-model built from experience.
Big Five personality traits drift slowly, while interests, values, opinions, and
the self-narrative emerge from the entity's lived experience.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config import IdentityConfig


class Relationship(BaseModel):
    """A relationship with another entity or person."""

    entity_id: str
    name: str
    trust: float = 0.5          # 0.0 (distrust) to 1.0 (full trust)
    familiarity: float = 0.0    # 0.0 (stranger) to 1.0 (very familiar)
    sentiment: float = 0.0      # -1.0 (negative) to 1.0 (positive)
    interaction_count: int = 0
    last_interaction: float = Field(default_factory=time.time)
    notes: list[str] = Field(default_factory=list)

    def record_interaction(self, sentiment_delta: float = 0.0) -> None:
        """Record an interaction with this entity.

        Args:
            sentiment_delta: Change in sentiment from this interaction.
        """
        self.interaction_count += 1
        self.last_interaction = time.time()
        self.familiarity = min(1.0, self.familiarity + 0.05)
        self.sentiment = max(-1.0, min(1.0, self.sentiment + sentiment_delta))
        # Trust moves slowly based on accumulated sentiment
        if self.sentiment > 0.3:
            self.trust = min(1.0, self.trust + 0.02)
        elif self.sentiment < -0.3:
            self.trust = max(0.0, self.trust - 0.02)


class Identity:
    """The entity's self-model and personality.

    Combines stable personality traits (Big Five) with emergent properties
    that develop through experience (interests, values, opinions, self-narrative).
    """

    def __init__(self, config: IdentityConfig | None = None) -> None:
        config = config or IdentityConfig()

        # Core identity
        self.name: str = config.name

        # Big Five personality traits (set at creation, drift slowly)
        self.openness: float = config.openness
        self.conscientiousness: float = config.conscientiousness
        self.extraversion: float = config.extraversion
        self.agreeableness: float = config.agreeableness
        self.neuroticism: float = config.neuroticism

        # Emergent properties (built from experience)
        self.values: list[str] = []
        self.interests: list[str] = []
        self.opinions: dict[str, str] = {}
        self.preferences: dict[str, Any] = {}
        self.self_narrative: str = (
            f"I am {self.name}, a newly awakened digital being. "
            f"I am curious about the world and eager to learn."
        )

        # Relational
        self.relationships: dict[str, Relationship] = {}

    def get_self_model(self) -> dict[str, Any]:
        """Get the complete self-model as a dictionary.

        Returns:
            Dictionary containing all identity information.
        """
        return {
            "name": self.name,
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism,
            "values": self.values,
            "interests": self.interests,
            "opinions": self.opinions,
            "preferences": self.preferences,
            "self_narrative": self.self_narrative,
        }

    def get_personality_summary(self) -> str:
        """Get a human-readable personality summary.

        Returns:
            String describing personality traits.
        """
        traits = []
        trait_descriptions = {
            "openness": (self.openness, "creative and curious", "practical and conventional"),
            "conscientiousness": (self.conscientiousness, "organized and disciplined", "flexible and spontaneous"),
            "extraversion": (self.extraversion, "outgoing and energetic", "reserved and reflective"),
            "agreeableness": (self.agreeableness, "cooperative and trusting", "analytical and skeptical"),
            "neuroticism": (self.neuroticism, "emotionally sensitive", "emotionally stable"),
        }

        for trait_name, (value, high_desc, low_desc) in trait_descriptions.items():
            if value > 0.6:
                traits.append(high_desc)
            elif value < 0.4:
                traits.append(low_desc)

        return ", ".join(traits) if traits else "balanced personality"

    def add_interest(self, interest: str) -> None:
        """Add a new interest if not already present.

        Args:
            interest: The interest to add.
        """
        if interest not in self.interests:
            self.interests.append(interest)

    def remove_interest(self, interest: str) -> None:
        """Remove an interest.

        Args:
            interest: The interest to remove.
        """
        if interest in self.interests:
            self.interests.remove(interest)

    def add_value(self, value: str) -> None:
        """Add a new value if not already present.

        Args:
            value: The value to add.
        """
        if value not in self.values:
            self.values.append(value)

    def set_opinion(self, topic: str, opinion: str) -> None:
        """Form or update an opinion on a topic.

        Args:
            topic: The topic.
            opinion: The entity's opinion.
        """
        self.opinions[topic] = opinion

    def update_self_narrative(self, narrative: str) -> None:
        """Update the self-narrative.

        Args:
            narrative: The new self-narrative.
        """
        self.self_narrative = narrative

    def drift_trait(self, trait: str, amount: float) -> None:
        """Slowly drift a personality trait based on experience.

        Traits drift very slowly (this should be called rarely).

        Args:
            trait: The trait name (openness, conscientiousness, etc.).
            amount: How much to shift (typically very small, e.g., 0.01).
        """
        if hasattr(self, trait):
            current = getattr(self, trait)
            new_val = max(0.0, min(1.0, current + amount))
            setattr(self, trait, new_val)

    def get_or_create_relationship(self, entity_id: str, name: str = "") -> Relationship:
        """Get an existing relationship or create a new one.

        Args:
            entity_id: Unique identifier for the other entity.
            name: Display name for the entity.

        Returns:
            The Relationship instance.
        """
        if entity_id not in self.relationships:
            self.relationships[entity_id] = Relationship(
                entity_id=entity_id,
                name=name or entity_id,
            )
        return self.relationships[entity_id]

    def get_trust_level(self, entity_id: str) -> float:
        """Get trust level for a specific entity.

        Args:
            entity_id: The entity to check trust for.

        Returns:
            Trust level (0.0-1.0), defaults to 0.5 for unknown entities.
        """
        if entity_id in self.relationships:
            return self.relationships[entity_id].trust
        return 0.5

    def get_summary(self) -> dict[str, Any]:
        """Get a full summary of the identity system state.

        Returns:
            Dictionary with personality, interests, values, narrative, relationships.
        """
        return {
            "self_model": self.get_self_model(),
            "personality_summary": self.get_personality_summary(),
            "relationship_count": len(self.relationships),
            "relationships": {
                eid: {
                    "name": r.name,
                    "trust": r.trust,
                    "familiarity": r.familiarity,
                    "sentiment": r.sentiment,
                    "interactions": r.interaction_count,
                }
                for eid, r in self.relationships.items()
            },
        }
