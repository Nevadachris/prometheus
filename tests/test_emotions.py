"""Comprehensive tests for the emotional model."""

import pytest

from prometheus.config import EmotionConfig
from prometheus.core.emotions import EmotionalState, EmotionalAppraisal, EmotionSystem


class TestEmotionalState:
    """Tests for the EmotionalState model."""

    def test_default_state(self) -> None:
        state = EmotionalState()
        assert state.valence == 0.1
        assert state.arousal == 0.3
        assert state.dominance == 0.5
        assert state.joy == 0.0
        assert state.stability == 0.5

    def test_to_dict(self) -> None:
        state = EmotionalState(joy=0.5, valence=0.3)
        d = state.to_dict()
        assert d["joy"] == 0.5
        assert d["valence"] == 0.3
        assert "stability" in d

    def test_mood_summary_positive(self) -> None:
        state = EmotionalState(valence=0.6, arousal=0.8, joy=0.5)
        summary = state.get_mood_summary()
        assert "positive" in summary
        assert "energized" in summary
        assert "joyful" in summary

    def test_mood_summary_negative(self) -> None:
        state = EmotionalState(valence=-0.6, arousal=0.2, sadness=0.5)
        summary = state.get_mood_summary()
        assert "negative" in summary
        assert "calm" in summary
        assert "sad" in summary

    def test_mood_summary_neutral(self) -> None:
        state = EmotionalState(valence=0.0, arousal=0.5)
        summary = state.get_mood_summary()
        assert "neutral" in summary

    def test_dominant_emotion(self) -> None:
        state = EmotionalState(joy=0.8, sadness=0.2, curiosity_affect=0.5)
        name, val = state.get_dominant_emotion()
        assert name == "joy"
        assert val == 0.8

    def test_dominant_emotion_all_zero(self) -> None:
        state = EmotionalState()
        name, val = state.get_dominant_emotion()
        # All zero, any could be dominant
        assert val == 0.0


class TestEmotionalAppraisal:
    """Tests for EmotionalAppraisal."""

    def test_default_appraisal(self) -> None:
        appraisal = EmotionalAppraisal()
        assert appraisal.valence_shift == 0.0
        assert appraisal.arousal_shift == 0.0

    def test_custom_appraisal(self) -> None:
        appraisal = EmotionalAppraisal(
            valence_shift=0.3,
            arousal_shift=0.2,
            joy_trigger=0.5,
        )
        assert appraisal.valence_shift == 0.3
        assert appraisal.joy_trigger == 0.5


class TestEmotionSystem:
    """Tests for the EmotionSystem manager."""

    @pytest.fixture
    def system(self) -> EmotionSystem:
        return EmotionSystem()

    def test_initial_state(self, system: EmotionSystem) -> None:
        state = system.get_state()
        assert state.valence == pytest.approx(0.1)
        assert state.arousal == pytest.approx(0.3)
        assert state.dominance == pytest.approx(0.5)

    def test_appraise_positive_event(self, system: EmotionSystem) -> None:
        appraisal = EmotionalAppraisal(
            valence_shift=0.3,
            arousal_shift=0.1,
            joy_trigger=0.5,
        )
        system.appraise(appraisal)
        state = system.get_state()
        assert state.valence > 0.1
        assert state.joy > 0.0

    def test_appraise_negative_event(self, system: EmotionSystem) -> None:
        appraisal = EmotionalAppraisal(
            valence_shift=-0.3,
            sadness_trigger=0.4,
        )
        system.appraise(appraisal)
        state = system.get_state()
        assert state.valence < 0.1
        assert state.sadness > 0.0

    def test_appraise_respects_stability(self, system: EmotionSystem) -> None:
        # High stability should reduce the impact
        system.state.stability = 0.9
        initial_valence = system.state.valence
        appraisal = EmotionalAppraisal(valence_shift=0.5)
        system.appraise(appraisal)
        shift_high_stability = system.state.valence - initial_valence

        # Reset and try with low stability
        system2 = EmotionSystem()
        system2.state.stability = 0.1
        initial_valence2 = system2.state.valence
        system2.appraise(appraisal)
        shift_low_stability = system2.state.valence - initial_valence2

        assert shift_low_stability > shift_high_stability

    def test_appraise_updates_momentum(self, system: EmotionSystem) -> None:
        appraisal = EmotionalAppraisal(valence_shift=0.5, arousal_shift=0.3)
        system.appraise(appraisal)
        assert system.state.momentum > 0.0

    def test_tick_decays_toward_baseline(self, system: EmotionSystem) -> None:
        system.state.valence = 0.8  # Above baseline (0.1)
        system.state.joy = 0.9

        for _ in range(50):
            system.tick(1.0)

        # Should have decayed toward baseline
        assert system.state.valence < 0.8
        assert system.state.joy < 0.9

    def test_tick_decays_emotions_toward_zero(self, system: EmotionSystem) -> None:
        system.state.joy = 0.5
        system.state.sadness = 0.3
        for _ in range(100):
            system.tick(1.0)
        assert system.state.joy < 0.1
        assert system.state.sadness < 0.1

    def test_tick_grows_stability(self, system: EmotionSystem) -> None:
        initial_stability = system.state.stability
        for _ in range(10):
            system.tick(1.0)
        assert system.state.stability > initial_stability

    def test_tick_decays_momentum(self, system: EmotionSystem) -> None:
        system.state.momentum = 0.8
        for _ in range(20):
            system.tick(1.0)
        assert system.state.momentum < 0.8

    def test_dimensional_values_stay_clamped(self, system: EmotionSystem) -> None:
        # Apply extreme appraisals
        extreme = EmotionalAppraisal(valence_shift=5.0, arousal_shift=5.0, dominance_shift=5.0)
        system.appraise(extreme)
        assert system.state.valence <= 1.0
        assert system.state.arousal <= 1.0
        assert system.state.dominance <= 1.0

        extreme_neg = EmotionalAppraisal(valence_shift=-10.0, arousal_shift=-10.0, dominance_shift=-10.0)
        system.appraise(extreme_neg)
        assert system.state.valence >= -1.0
        assert system.state.arousal >= 0.0
        assert system.state.dominance >= 0.0

    def test_discrete_emotions_clamped(self, system: EmotionSystem) -> None:
        appraisal = EmotionalAppraisal(joy_trigger=5.0, anger_trigger=5.0)
        system.appraise(appraisal)
        assert system.state.joy <= 1.0
        assert system.state.anger <= 1.0

    def test_get_mood_summary(self, system: EmotionSystem) -> None:
        summary = system.get_mood_summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_get_dict(self, system: EmotionSystem) -> None:
        d = system.get_dict()
        assert "valence" in d
        assert "arousal" in d
        assert "joy" in d

    def test_get_summary(self, system: EmotionSystem) -> None:
        summary = system.get_summary()
        assert "state" in summary
        assert "mood" in summary
        assert "dominant_emotion" in summary

    def test_create_appraisal_from_event_success(self, system: EmotionSystem) -> None:
        appraisal = system.create_appraisal_from_event("success", intensity=1.0)
        assert appraisal.valence_shift > 0
        assert appraisal.joy_trigger > 0

    def test_create_appraisal_from_event_failure(self, system: EmotionSystem) -> None:
        appraisal = system.create_appraisal_from_event("failure", intensity=1.0)
        assert appraisal.valence_shift < 0
        assert appraisal.sadness_trigger > 0

    def test_create_appraisal_from_event_novelty(self, system: EmotionSystem) -> None:
        appraisal = system.create_appraisal_from_event("novelty", intensity=1.0)
        assert appraisal.surprise_trigger > 0
        assert appraisal.curiosity_trigger > 0

    def test_create_appraisal_from_event_discovery(self, system: EmotionSystem) -> None:
        appraisal = system.create_appraisal_from_event("discovery", intensity=0.8)
        assert appraisal.valence_shift > 0
        assert appraisal.curiosity_trigger > 0

    def test_create_appraisal_intensity_scaling(self, system: EmotionSystem) -> None:
        low = system.create_appraisal_from_event("success", intensity=0.2)
        high = system.create_appraisal_from_event("success", intensity=1.0)
        assert high.valence_shift > low.valence_shift
        assert high.joy_trigger > low.joy_trigger

    def test_create_appraisal_unknown_event(self, system: EmotionSystem) -> None:
        appraisal = system.create_appraisal_from_event("unknown_xyz", intensity=1.0)
        assert appraisal.valence_shift == 0.0  # No template found

    def test_custom_config(self) -> None:
        config = EmotionConfig(
            baseline_valence=0.5,
            baseline_arousal=0.6,
            decay_rate=0.1,
        )
        system = EmotionSystem(config)
        assert system.state.valence == pytest.approx(0.5)
        assert system.state.arousal == pytest.approx(0.6)

    def test_emotional_cycle(self, system: EmotionSystem) -> None:
        """Test a full emotional cycle: event -> reaction -> decay -> baseline."""
        initial_valence = system.state.valence

        # Positive event happens
        appraisal = system.create_appraisal_from_event("discovery", intensity=0.8)
        system.appraise(appraisal)
        assert system.state.valence > initial_valence
        peak_valence = system.state.valence

        # Decay over time
        for _ in range(200):
            system.tick(1.0)

        # Should have decayed back toward baseline
        assert abs(system.state.valence - initial_valence) < abs(peak_valence - initial_valence)
