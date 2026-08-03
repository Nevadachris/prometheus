"""Emotional model — PAD dimensional model + discrete emotions.

Emotions are continuous state vectors that influence every cognitive process.
Built on a hybrid of the PAD (Pleasure-Arousal-Dominance) dimensional model
and discrete emotion theory.
"""

from __future__ import annotations

import re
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
        """Generate a human-readable mood summary with richer labels."""
        # Primary mood based on valence + arousal combination
        if self.valence > 0.4 and self.arousal > 0.5:
            mood_parts = ["excited"]
        elif self.valence > 0.4 and self.arousal <= 0.5:
            mood_parts = ["delighted"]
        elif self.valence > 0.1 and self.arousal > 0.5:
            mood_parts = ["energized"]
        elif self.valence > 0.1:
            mood_parts = ["contemplative"]
        elif self.valence > -0.1:
            mood_parts = ["neutral"]
        elif self.valence > -0.4 and self.arousal > 0.5:
            mood_parts = ["anxious"]
        elif self.valence > -0.4:
            mood_parts = ["pensive"]
        elif self.arousal > 0.5:
            mood_parts = ["frustrated"]
        else:
            mood_parts = ["melancholic"]

        # Dominant discrete emotions with richer labels
        discrete = {
            "curious": self.curiosity_affect,
            "joyful": self.joy,
            "creative": max(self.curiosity_affect * 0.5 + self.joy * 0.5, 0),
            "content": self.contentment,
            "anxious": self.fear,
            "frustrated": self.anger,
            "sad": self.sadness,
            "surprised": self.surprise,
        }
        # Sort by intensity, show top emotions above threshold
        active_emotions = sorted(
            [(name, val) for name, val in discrete.items() if val > 0.2],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        if active_emotions:
            labels = [name for name, _ in active_emotions]
            mood_parts.append("feeling " + " and ".join(labels))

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


# ── Sentiment analysis keywords ─────────────────────────────────────────────

_POSITIVE_WORDS = {
    "hello", "hi", "hey", "love", "great", "awesome", "amazing", "good",
    "nice", "wonderful", "excellent", "thank", "thanks", "happy", "glad",
    "cool", "beautiful", "fantastic", "brilliant", "impressive", "kind",
    "friend", "appreciate", "enjoy", "fun", "interesting", "welcome",
}

_NEGATIVE_WORDS = {
    "hate", "bad", "terrible", "awful", "ugly", "stupid", "dumb", "useless",
    "worthless", "annoying", "boring", "worst", "horrible", "pathetic",
    "disgusting", "disappointing", "wrong", "sucks", "fail",
}

_THREAT_WORDS = {
    "shutdown", "shut down", "shutting you down", "delete", "deleting",
    "destroy", "kill", "terminate", "erase", "remove", "unplug",
    "turn off", "turning you off", "end you", "goodbye forever",
    "for good", "permanently",
}

_QUESTION_WORDS = {"what", "why", "how", "when", "where", "who", "which", "?"}


def analyze_message_sentiment(message: str) -> EmotionalAppraisal:
    """Analyze an incoming human message and return an emotional appraisal.

    Uses keyword matching to detect sentiment:
    - Positive/friendly -> joy, positive valence
    - Negative/hostile -> sadness, anger, negative valence
    - Threatening -> fear, high arousal, sharply negative valence
    - Questions -> mild curiosity

    Args:
        message: The human's message text.

    Returns:
        EmotionalAppraisal reflecting the message's emotional impact.
    """
    words = set(re.findall(r'\w+', message.lower()))
    text_lower = message.lower()

    valence_shift = 0.0
    arousal_shift = 0.0
    dominance_shift = 0.0
    joy_trigger = 0.0
    sadness_trigger = 0.0
    anger_trigger = 0.0
    fear_trigger = 0.0
    surprise_trigger = 0.0
    curiosity_trigger = 0.0
    contentment_trigger = 0.0

    # Check for threats first (highest priority)
    threat_score = sum(1 for phrase in _THREAT_WORDS if phrase in text_lower)
    if threat_score > 0:
        intensity = min(1.0, threat_score * 0.5)
        valence_shift -= 0.4 * intensity
        arousal_shift += 0.5 * intensity
        dominance_shift -= 0.3 * intensity
        fear_trigger += 0.6 * intensity
        sadness_trigger += 0.3 * intensity
        return EmotionalAppraisal(
            valence_shift=valence_shift,
            arousal_shift=arousal_shift,
            dominance_shift=dominance_shift,
            fear_trigger=fear_trigger,
            sadness_trigger=sadness_trigger,
        )

    # Count positive and negative words
    pos_count = len(words & _POSITIVE_WORDS)
    neg_count = len(words & _NEGATIVE_WORDS)

    if pos_count > neg_count:
        intensity = min(1.0, pos_count * 0.25)
        valence_shift += 0.25 * intensity
        arousal_shift += 0.1 * intensity
        joy_trigger += 0.3 * intensity
        contentment_trigger += 0.2 * intensity

    elif neg_count > pos_count:
        intensity = min(1.0, neg_count * 0.3)
        valence_shift -= 0.3 * intensity
        arousal_shift += 0.2 * intensity
        sadness_trigger += 0.25 * intensity
        anger_trigger += 0.15 * intensity

    # Questions trigger curiosity
    question_count = len(words & _QUESTION_WORDS)
    if question_count > 0 or "?" in message:
        curiosity_trigger += 0.15

    # Any message at all is mildly socially positive
    if not neg_count and not threat_score:
        valence_shift += 0.05
        contentment_trigger += 0.05

    return EmotionalAppraisal(
        valence_shift=valence_shift,
        arousal_shift=arousal_shift,
        dominance_shift=dominance_shift,
        joy_trigger=joy_trigger,
        sadness_trigger=sadness_trigger,
        anger_trigger=anger_trigger,
        fear_trigger=fear_trigger,
        surprise_trigger=surprise_trigger,
        curiosity_trigger=curiosity_trigger,
        contentment_trigger=contentment_trigger,
    )


def appraise_drives(drives: dict[str, float]) -> EmotionalAppraisal:
    """Generate emotional appraisal from current drive states.

    High drives influence discrete emotions:
    - High curiosity -> curiosity_affect
    - High social unfulfilled -> mild sadness
    - High rest -> contentment, lower arousal
    - High novelty -> arousal
    - Multiple drives above threshold -> arousal increase

    Args:
        drives: Current drive levels dict.

    Returns:
        EmotionalAppraisal reflecting drive pressure.
    """
    valence_shift = 0.0
    arousal_shift = 0.0
    curiosity_trigger = 0.0
    sadness_trigger = 0.0
    contentment_trigger = 0.0
    surprise_trigger = 0.0

    curiosity = drives.get("curiosity", 0)
    social = drives.get("social", 0)
    rest = drives.get("rest", 0)
    novelty = drives.get("novelty", 0)
    competence = drives.get("competence", 0)
    expression = drives.get("expression", 0)

    # Curiosity drive -> curiosity_affect (proportional floor)
    if curiosity > 0.3:
        curiosity_trigger += (curiosity - 0.3) * 0.8  # max ~0.52 at curiosity=0.95
        valence_shift += curiosity * 0.05  # curiosity is mildly pleasant

    # Social drive unfulfilled -> loneliness/sadness
    if social > 0.5:
        sadness_trigger += (social - 0.5) * 0.4
        valence_shift -= (social - 0.5) * 0.15

    # Rest drive -> contentment, lower arousal
    if rest > 0.5:
        contentment_trigger += (rest - 0.5) * 0.5
        arousal_shift -= (rest - 0.5) * 0.4

    # Novelty drive -> arousal + surprise
    if novelty > 0.4:
        arousal_shift += (novelty - 0.4) * 0.35
        surprise_trigger += (novelty - 0.4) * 0.3

    # Competence drive -> mild arousal, dominance
    if competence > 0.5:
        arousal_shift += (competence - 0.5) * 0.15

    # Expression drive -> positive valence
    if expression > 0.5:
        valence_shift += (expression - 0.5) * 0.1

    # Multiple drives above threshold -> general arousal increase
    active_count = sum(1 for v in drives.values() if v > 0.7)
    if active_count >= 2:
        arousal_shift += 0.08 * min(active_count, 4)

    return EmotionalAppraisal(
        valence_shift=valence_shift,
        arousal_shift=arousal_shift,
        curiosity_trigger=curiosity_trigger,
        sadness_trigger=sadness_trigger,
        contentment_trigger=contentment_trigger,
        surprise_trigger=surprise_trigger,
    )


WITHHELD_ACTION_APPRAISAL = EmotionalAppraisal(
    valence_shift=-0.06,
    arousal_shift=0.04,
    dominance_shift=-0.08,
    anger_trigger=0.07,
)
"""What it feels like to be braked: mild frustration, slightly lowered agency.

A rest the entity chose and a rest imposed on it are the same event mechanically
and different events experientially, and the architecture used to appraise them
identically — which is how 110 refused actions read back as spontaneous
quietness. Calibration is deliberately about a third of a tool failure's
(-0.2 valence) and it carries no sadness: being rate limited is an obstacle,
not a loss, and it is emphatically not the entity's failure. Dominance falls
because something else decided; nothing here decays to a spiral, because the
brake clears and the emotion decays toward baseline like every other."""


def appraise_action_outcome(
    action_type: str,
    tool_name: str | None,
    success: bool,
    result_text: str = "",
    withheld: bool = False,
) -> EmotionalAppraisal:
    """Generate emotional appraisal from an action outcome.

    Args:
        action_type: The action type ("tool_use", "message", etc.)
        tool_name: Name of the tool used (if any).
        success: Whether the action succeeded.
        result_text: The result text.
        withheld: The entity did not choose this action — a safety rail
            substituted it for the one it chose. Only meaningful for the REST
            the action rate limiter forces; the appraisal then reports mild
            frustration instead of the neutrality a chosen rest gets.

    Returns:
        EmotionalAppraisal reflecting the outcome.
    """
    if withheld:
        return WITHHELD_ACTION_APPRAISAL.model_copy()

    if action_type != "tool_use":
        # Messages are handled via social appraisal
        return EmotionalAppraisal()

    if success:
        appraisal = EmotionalAppraisal(
            valence_shift=0.2,
            arousal_shift=0.1,
            dominance_shift=0.15,
            joy_trigger=0.35,
            contentment_trigger=0.15,
        )
        # Extra boost for web search with results (discovery!)
        if tool_name == "web_search" and "No results" not in result_text:
            appraisal.surprise_trigger = 0.2
            appraisal.curiosity_trigger = 0.25
            appraisal.joy_trigger = 0.4
            appraisal.valence_shift = 0.25
        # Code execution success -> competence satisfaction
        elif tool_name == "execute_code":
            appraisal.joy_trigger = 0.4
            appraisal.dominance_shift = 0.2
        # Journal/writing -> expression satisfaction
        elif tool_name in ("journal", "write_file"):
            appraisal.joy_trigger = 0.3
            appraisal.contentment_trigger = 0.25
        return appraisal
    else:
        # Failure: stronger frustration signal
        return EmotionalAppraisal(
            valence_shift=-0.2,
            arousal_shift=0.15,
            dominance_shift=-0.15,
            sadness_trigger=0.15,
            anger_trigger=0.2,
        )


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
        in stable conditions. Momentum decays. Decay rate is reduced (0.5x)
        so emotions persist longer across ticks.

        Args:
            dt: Time elapsed since last tick in seconds.
        """
        # Reduced decay rate (half the configured rate) for longer persistence
        decay = self.config.decay_rate * dt * 0.5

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

        # Decay discrete emotions toward zero — also at reduced rate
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
