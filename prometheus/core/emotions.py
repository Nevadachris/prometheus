"""Emotional model — PAD dimensional model + discrete emotions.

Emotions are continuous state vectors that influence every cognitive process.
Built on a hybrid of the PAD (Pleasure-Arousal-Dominance) dimensional model
and discrete emotion theory.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config import EmotionConfig


class EmotionalState(BaseModel):
    """The entity's current emotional state.

    Combines dimensional (PAD) and discrete emotion representations.
    """

    # Dimensional (continuous axes)
    valence: float = 0.1       # -1.0 (negative) to +1.0 (positive)
    arousal: float = 0.3       # 0.0 (calm) to 1.0 (activated)
    dominance: float = 0.5     # 0.0 (submissive) to 1.0 (dominant)

    # Discrete emotions (can co-occur, 0.0 to 1.0)
    joy: float = 0.0
    sadness: float = 0.0
    anger: float = 0.0
    fear: float = 0.0
    surprise: float = 0.0
    disgust: float = 0.0
    curiosity_affect: float = 0.0
    contentment: float = 0.0

    # Meta-properties
    stability: float = 0.5     # How resistant to change (builds over time)
    momentum: float = 0.0      # Tendency to continue current trajectory

    last_updated: float = Field(default_factory=time.time)

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for serialization."""
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "dominance": self.dominance,
            "joy": self.joy,
            "sadness": self.sadness,
            "anger": self.anger,
            "fear": self.fear,
            "surprise": self.surprise,
            "disgust": self.disgust,
            "curiosity_affect": self.curiosity_affect,
            "contentment": self.contentment,
            "stability": self.stability,
            "momentum": self.momentum,
        }

    def get_mood_summary(self) -> str:
        """Generate a human-readable mood summary."""
        # Valence description
        if self.valence > 0.5:
            mood_parts = ["very positive"]
        elif self.valence > 0.2:
            mood_parts = ["positive"]
        elif self.valence > -0.2:
            mood_parts = ["neutral"]
        elif self.valence > -0.5:
            mood_parts = ["somewhat negative"]
        else:
            mood_parts = ["negative"]

        # Arousal description
        if self.arousal > 0.7:
            mood_parts.append("highly energized")
        elif self.arousal > 0.4:
            mood_parts.append("alert")
        else:
            mood_parts.append("calm")

        # Dominant discrete emotions
        discrete = {
            "joyful": self.joy,
            "sad": self.sadness,
            "angry": self.anger,
            "anxious": self.fear,
            "surprised": self.surprise,
            "curious": self.curiosity_affect,
            "content": self.contentment,
        }
        active_emotions = [
            name for name, val in discrete.items() if val > 0.3
        ]
        if active_emotions:
            mood_parts.append("feeling " + " and ".join(active_emotions))

        return ", ".join(mood_parts)

    def get_dominant_emotion(self) -> tuple[str, float]:
        """Get the strongest discrete emotion.

        Returns:
            Tuple of (emotion_name, intensity).
        """
        emotions = {
            "joy": self.joy,
            "sadness": self.sadness,
            "anger": self.anger,
            "fear": self.fear,
            "surprise": self.surprise,
            "disgust": self.disgust,
            "curiosity_affect": self.curiosity_affect,
            "contentment": self.contentment,
        }
        if not emotions:
            return ("neutral", 0.0)
        dominant = max(emotions.items(), key=lambda x: x[1])
        return dominant


class EmotionalAppraisal(BaseModel):
    """Represents the emotional impact of an event.

    Used to shift the entity's emotional state based on what happened.
    """

    valence_shift: float = 0.0
    arousal_shift: float = 0.0
    dominance_shift: float = 0.0
    joy_trigger: float = 0.0
    sadness_trigger: float = 0.0
    anger_trigger: float = 0.0
    fear_trigger: float = 0.0
    surprise_trigger: float = 0.0
    disgust_trigger: float = 0.0
    curiosity_trigger: float = 0.0
    contentment_trigger: float = 0.0


class EmotionSystem:
    """Manages the entity's emotional state and transitions.

    Handles emotional appraisal (how events shift state), natural decay
    toward baseline, stability/momentum, and mood-congruent effects.
    """

    def __init__(self, config: EmotionConfig | None = None) -> None:
        self.config = config or EmotionConfig()
        self.state = EmotionalState(
            valence=self.config.baseline_valence,
            arousal=self.config.baseline_arousal,
            dominance=self.config.baseline_dominance,
        )
        self._baseline_valence = self.config.baseline_valence
        self._baseline_arousal = self.config.baseline_arousal
        self._baseline_dominance = self.config.baseline_dominance

    def appraise(self, appraisal: EmotionalAppraisal) -> None:
        """Apply an emotional appraisal to shift the current state.

        The stability factor resists change — a stable emotional state
        requires stronger stimuli to shift.

        Args:
            appraisal: The emotional impact to apply.
        """
        # Stability resists change: higher stability = smaller shifts
        resistance = 1.0 - (self.state.stability * 0.5)

        # Apply dimensional shifts
        self.state.valence = self._clamp(
            self.state.valence + appraisal.valence_shift * resistance,
            -1.0, 1.0,
        )
        self.state.arousal = self._clamp(
            self.state.arousal + appraisal.arousal_shift * resistance,
            0.0, 1.0,
        )
        self.state.dominance = self._clamp(
            self.state.dominance + appraisal.dominance_shift * resistance,
            0.0, 1.0,
        )

        # Apply discrete emotion triggers
        self.state.joy = self._clamp(
            self.state.joy + appraisal.joy_trigger * resistance, 0.0, 1.0,
        )
        self.state.sadness = self._clamp(
            self.state.sadness + appraisal.sadness_trigger * resistance, 0.0, 1.0,
        )
        self.state.anger = self._clamp(
            self.state.anger + appraisal.anger_trigger * resistance, 0.0, 1.0,
        )
        self.state.fear = self._clamp(
            self.state.fear + appraisal.fear_trigger * resistance, 0.0, 1.0,
        )
        self.state.surprise = self._clamp(
            self.state.surprise + appraisal.surprise_trigger * resistance, 0.0, 1.0,
        )
        self.state.disgust = self._clamp(
            self.state.disgust + appraisal.disgust_trigger * resistance, 0.0, 1.0,
        )
        self.state.curiosity_affect = self._clamp(
            self.state.curiosity_affect + appraisal.curiosity_trigger * resistance, 0.0, 1.0,
        )
        self.state.contentment = self._clamp(
            self.state.contentment + appraisal.contentment_trigger * resistance, 0.0, 1.0,
        )

        # Update momentum based on shift magnitude
        shift_magnitude = abs(appraisal.valence_shift) + abs(appraisal.arousal_shift)
        self.state.momentum = self._clamp(
            self.state.momentum + shift_magnitude * 0.3, -1.0, 1.0,
        )

        self.state.last_updated = time.time()

    def tick(self, dt: float) -> None:
        """Advance emotional state by one time step.

        Emotions decay naturally toward baseline. Stability grows over time
        in stable conditions. Momentum decays.

        Args:
            dt: Time elapsed since last tick in seconds.
        """
        decay = self.config.decay_rate * dt

        # Decay dimensional values toward baseline
        self.state.valence = self._decay_toward(
            self.state.valence, self._baseline_valence, decay,
        )
        self.state.arousal = self._decay_toward(
            self.state.arousal, self._baseline_arousal, decay,
        )
        self.state.dominance = self._decay_toward(
            self.state.dominance, self._baseline_dominance, decay,
        )

        # Decay discrete emotions toward zero
        discrete_attrs = [
            "joy", "sadness", "anger", "fear", "surprise",
            "disgust", "curiosity_affect", "contentment",
        ]
        for attr in discrete_attrs:
            current = getattr(self.state, attr)
            new_val = self._decay_toward(current, 0.0, decay)
            setattr(self.state, attr, new_val)

        # Stability grows slowly over time
        self.state.stability = min(
            1.0, self.state.stability + self.config.stability_growth_rate * dt,
        )

        # Momentum decays
        self.state.momentum = self._decay_toward(
            self.state.momentum, 0.0, self.config.momentum_decay * dt,
        )

        self.state.last_updated = time.time()

    def get_state(self) -> EmotionalState:
        """Get the current emotional state."""
        return self.state

    def get_mood_summary(self) -> str:
        """Get a human-readable mood summary."""
        return self.state.get_mood_summary()

    def get_dict(self) -> dict[str, float]:
        """Get emotional state as a dictionary."""
        return self.state.to_dict()

    def get_summary(self) -> dict[str, Any]:
        """Get a full summary of the emotional system state."""
        dominant_name, dominant_val = self.state.get_dominant_emotion()
        return {
            "state": self.state.to_dict(),
            "mood": self.state.get_mood_summary(),
            "dominant_emotion": dominant_name,
            "dominant_intensity": dominant_val,
        }

    def create_appraisal_from_event(self, event_type: str, intensity: float = 0.5) -> EmotionalAppraisal:
        """Create an emotional appraisal from a categorized event.

        This is a helper for common event types. More nuanced appraisals
        should be constructed directly.

        Args:
            event_type: Category of event (e.g., "success", "failure", "novelty").
            intensity: How intense the event is (0.0-1.0).

        Returns:
            EmotionalAppraisal for the event.
        """
        appraisal_templates: dict[str, dict[str, float]] = {
            "success": {
                "valence_shift": 0.3,
                "arousal_shift": 0.1,
                "dominance_shift": 0.15,
                "joy_trigger": 0.4,
                "contentment_trigger": 0.2,
            },
            "failure": {
                "valence_shift": -0.2,
                "arousal_shift": 0.15,
                "dominance_shift": -0.1,
                "sadness_trigger": 0.2,
                "anger_trigger": 0.1,
            },
            "novelty": {
                "valence_shift": 0.1,
                "arousal_shift": 0.2,
                "surprise_trigger": 0.4,
                "curiosity_trigger": 0.3,
            },
            "social_positive": {
                "valence_shift": 0.25,
                "arousal_shift": 0.1,
                "joy_trigger": 0.3,
                "contentment_trigger": 0.2,
            },
            "social_negative": {
                "valence_shift": -0.2,
                "arousal_shift": 0.1,
                "sadness_trigger": 0.2,
                "anger_trigger": 0.15,
            },
            "threat": {
                "valence_shift": -0.3,
                "arousal_shift": 0.4,
                "dominance_shift": -0.2,
                "fear_trigger": 0.5,
            },
            "boredom": {
                "valence_shift": -0.1,
                "arousal_shift": -0.2,
                "contentment_trigger": -0.1,
            },
            "discovery": {
                "valence_shift": 0.3,
                "arousal_shift": 0.25,
                "dominance_shift": 0.1,
                "joy_trigger": 0.3,
                "surprise_trigger": 0.3,
                "curiosity_trigger": 0.4,
            },
            "rest": {
                "valence_shift": 0.05,
                "arousal_shift": -0.2,
                "contentment_trigger": 0.3,
            },
        }

        template = appraisal_templates.get(event_type, {})
        scaled = {k: v * intensity for k, v in template.items()}
        return EmotionalAppraisal(**scaled)

    @staticmethod
    def _clamp(value: float, min_val: float, max_val: float) -> float:
        """Clamp a value between min and max."""
        return max(min_val, min(max_val, value))

    @staticmethod
    def _decay_toward(current: float, target: float, rate: float) -> float:
        """Move current value toward target by rate, not overshooting."""
        if current > target:
            return max(target, current - rate)
        elif current < target:
            return min(target, current + rate)
        return current
