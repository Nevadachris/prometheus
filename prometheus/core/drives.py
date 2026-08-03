"""Drive system — the engine of autonomous behavior.

Each drive is a continuous float (0.0-1.0) that builds up over time via
configurable decay rates and is satisfied by specific action categories.
When drives exceed their action threshold, they compete for the entity's
attention and influence what it decides to do.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config import DrivesConfig, DriveConfig

# How many seconds the refractory period lasts after satisfaction
REFRACTORY_DURATION = 60.0
# Accumulation rate multiplier when above threshold.
#
# This is what keeps an unsatisfied drive from parking at the hard cap, and at
# 0.2 it did not: three instrumented runs found five of the seven drives at
# 0.95 for nearly their whole duration (finding F7), which makes drive
# competition constant — the same drive wins every tick, decided by weights
# rather than by what the entity has and has not been doing. At 0.05 a starved
# drive climbs about a fifth as fast once it is already urgent, so it settles
# just above its own threshold and the overshoot stays a readable measure of
# how long it has gone unfed.
ABOVE_THRESHOLD_RATE_FACTOR = 0.05
# Accumulation rate multiplier during refractory period
REFRACTORY_RATE_FACTOR = 0.2
# Hard cap on drive values — prevents pinning at 1.0
DRIVE_HARD_CAP = 0.95


class Drive(BaseModel):
    """A single motivational drive."""

    name: str
    value: float = 0.0
    decay_rate: float = 0.01
    threshold: float = 0.7
    satisfaction_rate: float = 0.3
    weight: float = 1.0
    last_updated: float = Field(default_factory=time.time)
    last_satisfied: float = 0.0

    @property
    def is_active(self) -> bool:
        """Whether this drive has exceeded its action threshold."""
        return self.value >= self.threshold

    @property
    def urgency(self) -> float:
        """Weighted urgency score for drive competition.

        Drives above threshold get a bonus to urgency. The urgency score
        is used to determine which drive wins when multiple are active.
        """
        if self.value >= self.threshold:
            overshoot = (self.value - self.threshold) / (1.0 - self.threshold + 1e-9)
            return self.value * self.weight * (1.0 + overshoot)
        return self.value * self.weight

    @property
    def in_refractory(self) -> bool:
        """Whether this drive is in its refractory period after satisfaction."""
        if self.last_satisfied <= 0:
            return False
        return (time.time() - self.last_satisfied) < REFRACTORY_DURATION

    def tick(self, dt: float) -> bool:
        """Advance the drive by one time step.

        The drive value increases by decay_rate * dt, representing the
        natural build-up of the drive over time. Rate is reduced when:
        - Drive is above threshold (prevents 1.0 pinning)
        - Drive is in refractory period after satisfaction

        Args:
            dt: Time elapsed since last tick in seconds.

        Returns:
            True if the drive crossed its threshold during this tick.
        """
        was_below = self.value < self.threshold

        # Calculate effective rate with modifiers
        rate = self.decay_rate

        # Above threshold: accumulate at reduced rate to prevent pinning at 1.0
        if self.value >= self.threshold:
            rate *= ABOVE_THRESHOLD_RATE_FACTOR

        # Refractory period: further reduce accumulation
        if self.in_refractory:
            rate *= REFRACTORY_RATE_FACTOR

        self.value = min(DRIVE_HARD_CAP, self.value + rate * dt)
        self.last_updated = time.time()
        crossed = was_below and self.value >= self.threshold
        return crossed

    def satisfy(self, amount: float | None = None) -> float:
        """Reduce the drive value (satisfaction from action).

        Args:
            amount: How much to reduce. Defaults to satisfaction_rate.

        Returns:
            The new drive value after satisfaction.
        """
        reduction = amount if amount is not None else self.satisfaction_rate
        self.value = max(0.0, self.value - reduction)
        self.last_satisfied = time.time()
        return self.value

    def frustrate(self, amount: float = 0.1) -> float:
        """Increase the drive value (frustration from failed action).

        Args:
            amount: How much to increase.

        Returns:
            The new drive value after frustration.
        """
        self.value = min(DRIVE_HARD_CAP, self.value + amount)
        return self.value

    def set_value(self, value: float) -> None:
        """Set the drive to a specific value, clamped to [0.0, 1.0].

        Args:
            value: The new drive value.
        """
        self.value = max(0.0, min(DRIVE_HARD_CAP, value))
        self.last_updated = time.time()


# Maps action categories to the drives they satisfy.
#
# Writing pays EXPRESSION, never COMPETENCE — see `core/execution.py` and
# finding F2. `write_file` and `write` used to pay both, which meant a
# markdown document about a task satisfied the same drive as the task, for a
# fraction of the effort. The entity noticed before we did: 14 documents, zero
# executions, and its own dreams narrating the substitution. Competence is now
# paid where it can be observed rather than asserted — `shell` and
# `execute_code` succeeding, plus artifacts that actually ran (the loop's
# `_satisfy_tool_drives` holds that calibration).
ACTION_DRIVE_MAP: dict[str, list[str]] = {
    "web_search": ["curiosity", "novelty"],
    "read": ["curiosity", "competence"],
    "read_file": ["curiosity", "competence"],
    "chat": ["social", "expression"],
    "message": ["social", "expression"],
    "code": ["competence", "autonomy"],
    "execute_code": ["competence", "curiosity"],
    "journal": ["expression", "rest"],
    "write": ["expression"],
    "write_file": ["expression"],
    "create": ["expression", "autonomy"],
    "explore": ["curiosity", "novelty"],
    "rest": ["rest"],
    "reflect": ["rest", "autonomy"],
    "learn": ["competence", "curiosity"],
    "share": ["social", "expression"],
    "decide": ["autonomy"],
    "api_call": ["curiosity", "competence"],
    "thinking": ["curiosity"],
    "web_fetch": ["curiosity", "competence", "novelty"],
    "shell": ["competence", "autonomy", "novelty", "expression"],
}


class DriveSystem:
    """Manages all drives and their interactions.

    The drive system is the engine of autonomous behavior. Drives build up
    naturally over time and are satisfied by specific actions. When drives
    exceed their thresholds, they compete for the entity's attention.
    """

    def __init__(self, config: DrivesConfig | None = None) -> None:
        config = config or DrivesConfig()
        self.drives: dict[str, Drive] = {}
        self._init_drives(config)
        self._threshold_callbacks: list[Any] = []

    def _init_drives(self, config: DrivesConfig) -> None:
        """Initialize drives from configuration."""
        drive_configs: dict[str, DriveConfig] = {
            "curiosity": config.curiosity,
            "social": config.social,
            "competence": config.competence,
            "autonomy": config.autonomy,
            "novelty": config.novelty,
            "rest": config.rest,
            "expression": config.expression,
        }

        for name, dc in drive_configs.items():
            self.drives[name] = Drive(
                name=name,
                value=dc.initial_value,
                decay_rate=dc.decay_rate,
                threshold=dc.threshold,
                satisfaction_rate=dc.satisfaction_rate,
                weight=dc.weight,
            )

    def tick(self, dt: float) -> list[str]:
        """Advance all drives by one time step.

        Args:
            dt: Time elapsed since last tick in seconds.

        Returns:
            List of drive names that crossed their thresholds.
        """
        crossed = []
        for name, drive in self.drives.items():
            if drive.tick(dt):
                crossed.append(name)
        return crossed

    def satisfy_action(self, action_category: str, amount: float | None = None) -> list[str]:
        """Satisfy drives associated with an action category.

        Args:
            action_category: Category of the action taken (e.g., "web_search", "chat").
            amount: Override satisfaction amount. Uses drive's default if None.

        Returns:
            List of drive names that were satisfied.
        """
        drive_names = ACTION_DRIVE_MAP.get(action_category, [])
        satisfied = []
        for name in drive_names:
            if name in self.drives:
                self.drives[name].satisfy(amount)
                satisfied.append(name)
        return satisfied

    def get_state(self) -> dict[str, float]:
        """Get current drive levels as a dictionary.

        Returns:
            Dict mapping drive names to their current values.
        """
        return {name: drive.value for name, drive in self.drives.items()}

    def get_active_drives(self) -> list[Drive]:
        """Get drives that have exceeded their action threshold.

        Returns:
            List of active drives, sorted by urgency (highest first).
        """
        active = [d for d in self.drives.values() if d.is_active]
        return sorted(active, key=lambda d: d.urgency, reverse=True)

    def get_dominant_drive(self) -> Drive | None:
        """Get the most urgent active drive.

        Returns:
            The drive with the highest urgency, or None if no drives are active.
        """
        active = self.get_active_drives()
        return active[0] if active else None

    def get_drive(self, name: str) -> Drive:
        """Get a specific drive by name.

        Args:
            name: The drive name.

        Returns:
            The Drive instance.

        Raises:
            KeyError: If the drive doesn't exist.
        """
        return self.drives[name]

    def get_summary(self) -> dict[str, Any]:
        """Get a full summary of the drive system state.

        Returns:
            Dictionary with drive states, active drives, and dominant drive.
        """
        dominant = self.get_dominant_drive()
        return {
            "drives": {
                name: {
                    "value": drive.value,
                    "threshold": drive.threshold,
                    "is_active": drive.is_active,
                    "urgency": drive.urgency,
                }
                for name, drive in self.drives.items()
            },
            "active_drives": [d.name for d in self.get_active_drives()],
            "dominant_drive": dominant.name if dominant else None,
        }

    def any_drive_active(self) -> bool:
        """Check if any drive has exceeded its threshold."""
        return any(d.is_active for d in self.drives.values())

    def overall_arousal(self) -> float:
        """Calculate overall arousal from drive levels.

        Higher drive values across the board = higher arousal.
        Used to modulate the consciousness loop tick rate.

        Returns:
            Float between 0.0 and 1.0 representing overall drive pressure.
        """
        if not self.drives:
            return 0.0
        values = [d.value * d.weight for d in self.drives.values()]
        weights = [d.weight for d in self.drives.values()]
        return sum(values) / sum(weights)
