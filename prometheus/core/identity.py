"""Identity and personality system.

Identity isn't a static prompt — it's an evolving self-model built from experience.
Big Five personality traits drift slowly, while interests, values, opinions, and
the self-narrative emerge from the entity's lived experience.

Because identity is the slowest-moving, least-reversible state the entity has,
this module also owns the gate on what may enter it. A live run stored the
interest "new interest this experience revealed" and the value "new value" —
the reflection prompt's own JSON template handed straight back — and those
strings then rode into every prompt, every snapshot and the next reflection
pass as if the entity had discovered something about itself (finding F5).
`IDENTITY_FIELD_HINTS` is the one place those example strings are written; the
reflection prompt renders from it and `validate_identity_text` refuses anything
that echoes it, is a placeholder, or is empty.
"""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config import IdentityConfig
from prometheus.core.similarity import text_similarity

# The example text the reflection prompt shows for each field it asks about.
# ONE source: `background._build_identity_messages` renders its JSON template
# from this dict, and `validate_identity_text` rejects candidates that echo it.
# Two copies would drift, and the failure would be silent in the worst
# direction — the validator quietly stops recognizing the exact string the
# prompt is teaching the model to produce.
IDENTITY_FIELD_HINTS: dict[str, str] = {
    "interests": "new interest this experience revealed",
    "values": "new value",
    "self_narrative": "revised 2-3 sentence first-person narrative",
    "relationship_note": "what you noticed about the person you talk to",
    "reasoning": "why these changes, citing what happened",
}

# Text that says nothing about this entity, whatever field it arrives in.
# Matched after normalization (lowercased, punctuation and leading articles
# stripped), so "N/A.", "n/a" and "  NA  " are one entry. Anything that
# normalizes to nothing at all ("...", "—", "?") is caught as empty before it
# reaches this set.
PLACEHOLDER_TEXTS: frozenset[str] = frozenset({
    "n a", "na", "nil", "none", "null", "no change", "nothing", "unchanged",
    "same", "same as before", "unknown", "todo", "tbd", "to be determined",
    "placeholder", "example", "sample", "string", "text", "value", "values",
    "interest", "interests", "new", "new values", "new interest",
    "new interests", "self", "self narrative", "narrative",
    "your interest here", "your value here", "insert here", "etc",
    "and so on", "list of interests", "list of values",
})
# "new value" is deliberately NOT in that set: it is the values field's hint
# verbatim, and letting the echo rule own it keeps the reported reason honest
# about where the text came from.

# A candidate this close (Jaccard, `core/similarity`) to a field hint is the
# prompt's own example wearing slightly different words.
DEFAULT_HINT_ECHO_THRESHOLD = 0.8

# Below this many characters there is no room for a real interest or value.
MIN_IDENTITY_TEXT_CHARS = 3

# The self-narrative is the story that survives restarts; a two-word one is a
# failed generation, not a revision.
MIN_NARRATIVE_CHARS = 20

# Rejection reasons — the identity analogue of a decision's `parse_path`. Every
# refusal is logged with exactly one of these.
REJECT_EMPTY = "empty"
REJECT_TOO_SHORT = "too_short"
REJECT_PLACEHOLDER = "placeholder"
REJECT_SCHEMA_ECHO = "echoes_schema_hint"
REJECT_TEMPLATE_MARKUP = "template_markup"

# `<your interest here>`, `[interest]`, `{{value}}` — a template the model
# failed to fill in rather than an answer.
_MARKUP_RE = re.compile(r"^\s*[<\[{]+.*[>\]}]+\s*$")

# Articles and other function words that carry no signal when deciding whether
# two short phrases are the same phrase.
_NORMALIZE_STRIP = re.compile(r"[^a-z0-9\s]+")
_LEADING_ARTICLES = ("a ", "an ", "the ")


def _normalize_identity_text(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace, strip a leading article."""
    normalized = _NORMALIZE_STRIP.sub(" ", text.lower())
    normalized = " ".join(normalized.split())
    for article in _LEADING_ARTICLES:
        if normalized.startswith(article):
            normalized = normalized[len(article):]
            break
    return normalized


def validate_identity_text(
    field: str,
    value: str,
    *,
    hint_threshold: float = DEFAULT_HINT_ECHO_THRESHOLD,
) -> str | None:
    """Why this text may not enter the self-model, or None if it may.

    The gate finding F5 asked for: a mutation is validated BEFORE it is
    applied, and a refusal names its reason so the refusal itself is auditable
    rather than a silent no-op.

    Args:
        field: The self-model field this text is destined for — used to pick
            the minimum length and the hint it must not echo. Unknown fields
            are still checked against every hint and the placeholder set.
        value: The candidate text, as the model produced it.
        hint_threshold: Jaccard similarity at or above which the candidate
            counts as an echo of a field hint. Above 1.0 disables echo
            detection (a fraction cannot reach it), leaving the exact-match
            and placeholder rules in force.

    Returns:
        One of the `REJECT_*` reasons, or None when the text is usable.
    """
    if not value or not value.strip():
        return REJECT_EMPTY

    stripped = value.strip()
    if _MARKUP_RE.match(stripped):
        return REJECT_TEMPLATE_MARKUP

    normalized = _normalize_identity_text(stripped)
    if not normalized:
        return REJECT_EMPTY
    if normalized in PLACEHOLDER_TEXTS:
        return REJECT_PLACEHOLDER

    minimum = (
        MIN_NARRATIVE_CHARS if field == "self_narrative"
        else MIN_IDENTITY_TEXT_CHARS
    )
    if len(stripped) < minimum:
        return REJECT_TOO_SHORT

    # An echo of the prompt's own example, for this field or any other: a
    # model that pastes the template back does not reliably paste it into the
    # field it came from.
    for hint in IDENTITY_FIELD_HINTS.values():
        if normalized == _normalize_identity_text(hint):
            return REJECT_SCHEMA_ECHO
        if hint_threshold <= 1.0 and text_similarity(stripped, hint) >= hint_threshold:
            return REJECT_SCHEMA_ECHO

    return None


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
