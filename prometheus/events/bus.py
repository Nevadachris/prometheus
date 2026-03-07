"""Internal async pub/sub event bus for all system communication.

Supports namespaced events for future multi-agent scenarios.
Event names use dot-separated namespaces: "entity.prometheus.drive.threshold_crossed"
"""

import asyncio
import logging
from collections import defaultdict
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)

EventHandler = Callable[..., Coroutine[Any, Any, None]]


class EventBus:
    """Async pub/sub event bus with namespace support.

    Events are dot-separated strings. Subscribers can listen to:
    - Exact events: "drive.threshold_crossed"
    - Wildcard namespaces: "drive.*" (matches any event under "drive.")
    - Global wildcard: "*" (matches all events)
    """

    def __init__(self, namespace: str = "default") -> None:
        self._namespace = namespace
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)
        self._lock = asyncio.Lock()

    @property
    def namespace(self) -> str:
        """The namespace for this event bus instance."""
        return self._namespace

    def _full_event_name(self, event: str) -> str:
        """Create fully qualified event name with namespace."""
        return f"{self._namespace}.{event}"

    async def on(self, event: str, handler: EventHandler) -> None:
        """Subscribe to an event.

        Args:
            event: Event name (can use wildcards like "drive.*").
            handler: Async callback function.
        """
        async with self._lock:
            self._handlers[event].append(handler)

    async def off(self, event: str, handler: EventHandler) -> None:
        """Unsubscribe from an event.

        Args:
            event: Event name to unsubscribe from.
            handler: The handler to remove.
        """
        async with self._lock:
            if event in self._handlers:
                try:
                    self._handlers[event].remove(handler)
                except ValueError:
                    pass

    async def emit(self, event: str, data: Any = None) -> None:
        """Emit an event to all matching subscribers.

        Matches exact event names, wildcard patterns, and global wildcards.

        Args:
            event: Event name to emit.
            data: Event payload data.
        """
        full_event = self._full_event_name(event)
        matching_handlers: list[EventHandler] = []

        async with self._lock:
            if event in self._handlers:
                matching_handlers.extend(self._handlers[event])

            if full_event in self._handlers:
                matching_handlers.extend(self._handlers[full_event])

            parts = event.split(".")
            for i in range(len(parts)):
                wildcard = ".".join(parts[:i + 1]) + ".*" if i < len(parts) - 1 else ""
                if wildcard and wildcard in self._handlers:
                    matching_handlers.extend(self._handlers[wildcard])
                pattern = ".".join(parts[:i]) + ".*" if i > 0 else "*"
                if pattern in self._handlers:
                    matching_handlers.extend(self._handlers[pattern])

            if "*" in self._handlers:
                matching_handlers.extend(self._handlers["*"])

        seen = set()
        unique_handlers = []
        for h in matching_handlers:
            if id(h) not in seen:
                seen.add(id(h))
                unique_handlers.append(h)

        for handler in unique_handlers:
            try:
                await handler(event, data)
            except Exception:
                logger.exception(f"Error in event handler for '{event}'")

    async def emit_nowait(self, event: str, data: Any = None) -> None:
        """Emit an event without waiting for handlers to complete.

        Args:
            event: Event name to emit.
            data: Event payload data.
        """
        asyncio.create_task(self.emit(event, data))

    def handler_count(self, event: str | None = None) -> int:
        """Get the number of registered handlers.

        Args:
            event: If specified, count only handlers for this event.
                   If None, count all handlers.
        """
        if event is not None:
            return len(self._handlers.get(event, []))
        return sum(len(handlers) for handlers in self._handlers.values())

    async def clear(self) -> None:
        """Remove all event handlers."""
        async with self._lock:
            self._handlers.clear()
