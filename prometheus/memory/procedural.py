"""Procedural memory — learned patterns, skills, and action templates.

Stores successful action sequences, strategies, and learned behaviors
that the entity can recall and apply to similar situations.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class ActionTemplate(BaseModel):
    """A learned action pattern or skill."""

    name: str
    description: str = ""
    trigger_conditions: list[str] = Field(default_factory=list)
    action_sequence: list[str] = Field(default_factory=list)
    drives_satisfied: list[str] = Field(default_factory=list)
    success_count: int = 0
    failure_count: int = 0
    last_used: float = Field(default_factory=time.time)
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        """Calculate the success rate of this action template."""
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.5  # Unknown, assume neutral
        return self.success_count / total

    @property
    def confidence(self) -> float:
        """Confidence based on usage frequency and success rate.

        More usage with higher success = higher confidence.
        """
        total = self.success_count + self.failure_count
        usage_factor = min(1.0, total / 10.0)  # Max confidence at 10+ uses
        return self.success_rate * usage_factor

    def record_outcome(self, success: bool) -> None:
        """Record the outcome of using this template.

        Args:
            success: Whether the action was successful.
        """
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
        self.last_used = time.time()


class ProceduralMemory:
    """Stores and retrieves learned action patterns and skills.

    When the entity successfully completes an action sequence, it can be
    stored as a template for future use. Templates with higher success
    rates and confidence are preferred.
    """

    def __init__(self) -> None:
        self._templates: dict[str, ActionTemplate] = {}

    async def store(self, template: ActionTemplate) -> str:
        """Store a new action template or update an existing one.

        Args:
            template: The action template to store.

        Returns:
            The template name.
        """
        if template.name in self._templates:
            existing = self._templates[template.name]
            existing.success_count += template.success_count
            existing.failure_count += template.failure_count
            existing.last_used = time.time()
            if template.action_sequence:
                existing.action_sequence = template.action_sequence
        else:
            self._templates[template.name] = template

        return template.name

    async def retrieve(
        self,
        trigger: str | None = None,
        drive: str | None = None,
        min_confidence: float = 0.0,
    ) -> list[ActionTemplate]:
        """Retrieve action templates matching criteria.

        Args:
            trigger: Trigger condition to match against.
            drive: Drive that needs to be satisfied.
            min_confidence: Minimum confidence threshold.

        Returns:
            List of matching templates sorted by confidence.
        """
        results = []
        for template in self._templates.values():
            if min_confidence > 0 and template.confidence < min_confidence:
                continue

            if trigger and not any(
                trigger.lower() in cond.lower() for cond in template.trigger_conditions
            ):
                continue

            if drive and drive not in template.drives_satisfied:
                continue

            results.append(template)

        return sorted(results, key=lambda t: t.confidence, reverse=True)

    async def get_template(self, name: str) -> ActionTemplate | None:
        """Get a specific template by name.

        Args:
            name: The template name.

        Returns:
            The template or None.
        """
        return self._templates.get(name)

    async def record_outcome(self, name: str, success: bool) -> None:
        """Record the outcome of using a template.

        Args:
            name: Template name.
            success: Whether it was successful.
        """
        if name in self._templates:
            self._templates[name].record_outcome(success)

    async def get_best_for_drive(self, drive: str) -> ActionTemplate | None:
        """Get the highest-confidence template for a given drive.

        Args:
            drive: The drive to satisfy.

        Returns:
            Best template or None.
        """
        candidates = await self.retrieve(drive=drive)
        return candidates[0] if candidates else None

    async def remove(self, name: str) -> bool:
        """Remove a template.

        Args:
            name: Template name.

        Returns:
            True if removed.
        """
        if name in self._templates:
            del self._templates[name]
            return True
        return False

    async def count(self) -> int:
        """Get total number of stored templates."""
        return len(self._templates)

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of procedural memory state."""
        templates = sorted(
            self._templates.values(),
            key=lambda t: t.confidence,
            reverse=True,
        )
        return {
            "total_templates": len(self._templates),
            "templates": [
                {
                    "name": t.name,
                    "confidence": t.confidence,
                    "success_rate": t.success_rate,
                    "total_uses": t.success_count + t.failure_count,
                    "drives": t.drives_satisfied,
                }
                for t in templates[:20]
            ],
        }
