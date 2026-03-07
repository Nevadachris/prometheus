"""Comprehensive tests for the drive system."""

import pytest

from prometheus.config import DrivesConfig, DriveConfig
from prometheus.core.drives import Drive, DriveSystem, ACTION_DRIVE_MAP, DRIVE_HARD_CAP


class TestDrive:
    """Tests for individual Drive behavior."""

    def test_initial_state(self) -> None:
        drive = Drive(name="curiosity", value=0.3, decay_rate=0.02, threshold=0.7)
        assert drive.value == 0.3
        assert not drive.is_active
        assert drive.name == "curiosity"

    def test_tick_increases_value(self) -> None:
        drive = Drive(name="test", value=0.0, decay_rate=0.1, threshold=0.5)
        drive.tick(1.0)
        assert drive.value == pytest.approx(0.1)

    def test_tick_with_dt(self) -> None:
        drive = Drive(name="test", value=0.0, decay_rate=0.1, threshold=0.5)
        drive.tick(5.0)
        assert drive.value == pytest.approx(0.5)

    def test_tick_caps_at_hard_cap(self) -> None:
        drive = Drive(name="test", value=0.90, decay_rate=0.5, threshold=0.99)
        drive.tick(2.0)
        assert drive.value == DRIVE_HARD_CAP

    def test_tick_returns_true_on_threshold_crossing(self) -> None:
        drive = Drive(name="test", value=0.65, decay_rate=0.1, threshold=0.7)
        crossed = drive.tick(1.0)
        assert crossed is True
        assert drive.is_active

    def test_tick_returns_false_when_already_above(self) -> None:
        drive = Drive(name="test", value=0.8, decay_rate=0.1, threshold=0.7)
        crossed = drive.tick(1.0)
        assert crossed is False

    def test_tick_returns_false_when_below(self) -> None:
        drive = Drive(name="test", value=0.1, decay_rate=0.01, threshold=0.7)
        crossed = drive.tick(1.0)
        assert crossed is False

    def test_satisfy_reduces_value(self) -> None:
        drive = Drive(name="test", value=0.8, satisfaction_rate=0.3)
        new_val = drive.satisfy()
        assert new_val == pytest.approx(0.5)
        assert drive.value == pytest.approx(0.5)

    def test_satisfy_custom_amount(self) -> None:
        drive = Drive(name="test", value=0.8, satisfaction_rate=0.3)
        new_val = drive.satisfy(amount=0.5)
        assert new_val == pytest.approx(0.3)

    def test_satisfy_floors_at_zero(self) -> None:
        drive = Drive(name="test", value=0.2, satisfaction_rate=0.5)
        new_val = drive.satisfy()
        assert new_val == 0.0

    def test_frustrate_increases_value(self) -> None:
        drive = Drive(name="test", value=0.5)
        new_val = drive.frustrate(0.2)
        assert new_val == pytest.approx(0.7)

    def test_frustrate_caps_at_hard_cap(self) -> None:
        drive = Drive(name="test", value=0.9)
        new_val = drive.frustrate(0.5)
        assert new_val == DRIVE_HARD_CAP

    def test_set_value_clamps(self) -> None:
        drive = Drive(name="test")
        drive.set_value(1.5)
        assert drive.value == DRIVE_HARD_CAP
        drive.set_value(-0.5)
        assert drive.value == 0.0

    def test_urgency_below_threshold(self) -> None:
        drive = Drive(name="test", value=0.3, weight=1.0, threshold=0.7)
        assert drive.urgency == pytest.approx(0.3)

    def test_urgency_above_threshold(self) -> None:
        drive = Drive(name="test", value=0.85, weight=1.0, threshold=0.7)
        # Above threshold gets a bonus
        assert drive.urgency > 0.85

    def test_urgency_respects_weight(self) -> None:
        d1 = Drive(name="high", value=0.5, weight=2.0, threshold=0.7)
        d2 = Drive(name="low", value=0.5, weight=0.5, threshold=0.7)
        assert d1.urgency > d2.urgency

    def test_is_active(self) -> None:
        drive = Drive(name="test", value=0.5, threshold=0.7)
        assert not drive.is_active
        drive.value = 0.7
        assert drive.is_active
        drive.value = 0.9
        assert drive.is_active


class TestDriveSystem:
    """Tests for the DriveSystem manager."""

    @pytest.fixture
    def system(self) -> DriveSystem:
        return DriveSystem()

    def test_initializes_all_seven_drives(self, system: DriveSystem) -> None:
        expected = {"curiosity", "social", "competence", "autonomy", "novelty", "rest", "expression"}
        assert set(system.drives.keys()) == expected

    def test_initial_values_from_config(self, system: DriveSystem) -> None:
        assert system.drives["curiosity"].value == 0.3
        assert system.drives["social"].value == 0.2
        assert system.drives["rest"].value == 0.0

    def test_tick_advances_all_drives(self, system: DriveSystem) -> None:
        initial = {name: d.value for name, d in system.drives.items()}
        system.tick(1.0)
        for name, drive in system.drives.items():
            assert drive.value > initial[name], f"{name} should have increased"

    def test_tick_returns_threshold_crossings(self) -> None:
        config = DrivesConfig(
            curiosity=DriveConfig(initial_value=0.69, decay_rate=0.02, threshold=0.7),
        )
        system = DriveSystem(config)
        crossed = system.tick(1.0)
        assert "curiosity" in crossed

    def test_satisfy_action(self, system: DriveSystem) -> None:
        system.drives["curiosity"].value = 0.8
        system.drives["novelty"].value = 0.7
        satisfied = system.satisfy_action("web_search")
        assert "curiosity" in satisfied
        assert "novelty" in satisfied
        assert system.drives["curiosity"].value < 0.8
        assert system.drives["novelty"].value < 0.7

    def test_satisfy_action_unknown_category(self, system: DriveSystem) -> None:
        result = system.satisfy_action("unknown_action_xyz")
        assert result == []

    def test_get_state(self, system: DriveSystem) -> None:
        state = system.get_state()
        assert len(state) == 7
        assert "curiosity" in state
        assert isinstance(state["curiosity"], float)

    def test_get_active_drives(self, system: DriveSystem) -> None:
        system.drives["curiosity"].value = 0.8
        system.drives["novelty"].value = 0.9
        system.drives["social"].value = 0.1
        active = system.get_active_drives()
        names = [d.name for d in active]
        assert "curiosity" in names
        assert "novelty" in names
        assert "social" not in names

    def test_active_drives_sorted_by_urgency(self, system: DriveSystem) -> None:
        system.drives["curiosity"].value = 0.75
        system.drives["novelty"].value = 0.95
        active = system.get_active_drives()
        if len(active) >= 2:
            assert active[0].urgency >= active[1].urgency

    def test_get_dominant_drive(self, system: DriveSystem) -> None:
        system.drives["curiosity"].value = 0.8
        system.drives["novelty"].value = 0.95
        dominant = system.get_dominant_drive()
        assert dominant is not None
        assert dominant.name in ("curiosity", "novelty")

    def test_get_dominant_drive_none_when_inactive(self, system: DriveSystem) -> None:
        for drive in system.drives.values():
            drive.value = 0.1
        assert system.get_dominant_drive() is None

    def test_get_drive(self, system: DriveSystem) -> None:
        drive = system.get_drive("curiosity")
        assert drive.name == "curiosity"

    def test_get_drive_unknown(self, system: DriveSystem) -> None:
        with pytest.raises(KeyError):
            system.get_drive("nonexistent")

    def test_any_drive_active(self, system: DriveSystem) -> None:
        for d in system.drives.values():
            d.value = 0.1
        assert not system.any_drive_active()

        system.drives["curiosity"].value = 0.8
        assert system.any_drive_active()

    def test_overall_arousal(self, system: DriveSystem) -> None:
        for d in system.drives.values():
            d.value = 0.0
        assert system.overall_arousal() == pytest.approx(0.0)

        for d in system.drives.values():
            d.value = DRIVE_HARD_CAP
        assert system.overall_arousal() == pytest.approx(DRIVE_HARD_CAP)

    def test_get_summary(self, system: DriveSystem) -> None:
        system.drives["curiosity"].value = 0.8
        summary = system.get_summary()
        assert "drives" in summary
        assert "active_drives" in summary
        assert "dominant_drive" in summary
        assert "curiosity" in summary["active_drives"]

    def test_custom_config(self) -> None:
        config = DrivesConfig(
            curiosity=DriveConfig(initial_value=0.9, decay_rate=0.05, threshold=0.3),
        )
        system = DriveSystem(config)
        assert system.drives["curiosity"].value == 0.9
        assert system.drives["curiosity"].decay_rate == 0.05
        assert system.drives["curiosity"].is_active  # 0.9 > 0.3

    def test_drive_decay_over_multiple_ticks(self) -> None:
        config = DrivesConfig(
            curiosity=DriveConfig(initial_value=0.0, decay_rate=0.1, threshold=0.7),
        )
        system = DriveSystem(config)
        for _ in range(10):
            system.tick(1.0)
        # After 10 seconds, value should be high but rate slows above threshold
        # so it won't necessarily reach 1.0 in exactly 10 ticks
        assert system.drives["curiosity"].value > 0.7

    def test_satisfy_then_rebuild(self) -> None:
        config = DrivesConfig(
            curiosity=DriveConfig(
                initial_value=0.8, decay_rate=0.1, threshold=0.7,
                satisfaction_rate=0.5,
            ),
        )
        system = DriveSystem(config)
        assert system.drives["curiosity"].is_active

        system.satisfy_action("web_search")
        assert system.drives["curiosity"].value < 0.7
        assert not system.drives["curiosity"].is_active

        # With refractory period, rebuild is slower — takes longer to cross threshold
        # After 5 ticks, drive should have started rebuilding but not yet be active
        for _ in range(5):
            system.tick(1.0)
        post_value = system.drives["curiosity"].value
        assert post_value > 0.3  # Should have grown from satisfied value

        # After enough ticks (past 60s refractory window), it does cross threshold
        for _ in range(80):
            system.tick(1.0)
        assert system.drives["curiosity"].value > 0.7


class TestActionDriveMap:
    """Tests for the action-to-drive mapping."""

    def test_web_search_satisfies_curiosity_and_novelty(self) -> None:
        assert "curiosity" in ACTION_DRIVE_MAP["web_search"]
        assert "novelty" in ACTION_DRIVE_MAP["web_search"]

    def test_chat_satisfies_social(self) -> None:
        assert "social" in ACTION_DRIVE_MAP["chat"]

    def test_journal_satisfies_expression(self) -> None:
        assert "expression" in ACTION_DRIVE_MAP["journal"]

    def test_rest_satisfies_rest(self) -> None:
        assert "rest" in ACTION_DRIVE_MAP["rest"]

    def test_thinking_satisfies_curiosity(self) -> None:
        assert "curiosity" in ACTION_DRIVE_MAP["thinking"]

    def test_all_drives_coverable(self) -> None:
        all_drives = {"curiosity", "social", "competence", "autonomy", "novelty", "rest", "expression"}
        covered = set()
        for drives in ACTION_DRIVE_MAP.values():
            covered.update(drives)
        assert all_drives.issubset(covered), f"Missing: {all_drives - covered}"
