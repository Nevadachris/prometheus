"""WebSocket endpoint for real-time consciousness state streaming.

Clients connect and receive full cognitive state updates on every tick.
Also supports incoming chat messages via WebSocket.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

ws_router = APIRouter()

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self) -> None:
        self._connections: list[WebSocket] = []
        self._events_registered: bool = False

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a new connection."""
        await websocket.accept()
        self._connections.append(websocket)
        logger.info(f"WebSocket client connected ({len(self._connections)} total)")

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a disconnected client."""
        if websocket in self._connections:
            self._connections.remove(websocket)
        logger.info(f"WebSocket client disconnected ({len(self._connections)} total)")

    async def broadcast(self, data: dict[str, Any]) -> None:
        """Send data to all connected clients."""
        disconnected = []
        for ws in self._connections:
            try:
                await ws.send_json(data)
            except Exception:
                disconnected.append(ws)

        for ws in disconnected:
            self.disconnect(ws)

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    async def register_events_once(self, event_bus: Any) -> None:
        """Register event handlers exactly once, not per-connection.

        This prevents N² message duplication when multiple WebSocket
        clients are connected (e.g., React StrictMode double-mount).
        """
        if self._events_registered:
            return
        self._events_registered = True

        async def on_tick(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "tick", "data": data})

        async def on_thought(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "thought", "data": data})

        async def on_dream(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "dream", "data": data})

        async def on_drive_crossed(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "drive_threshold", "data": data})

        async def on_message(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "chat_response", "data": data})

        async def on_action(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({"type": "action", "data": data})

        # The goal layer and the background mind stream too, so the Observer's
        # Goals panel and Background Mind feed are live rather than polled.
        # Each carries the emitting event name, because the subtype (`spawned`
        # vs `status_changed`, `dream` vs `identity_reflection`) is the thing
        # the panel renders differently.
        async def on_goal(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({
                "type": "goal",
                "data": {**(data or {}), "event": event,
                         "subtype": event.split(".", 1)[-1]},
            })

        async def on_background(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({
                "type": "background",
                "data": {**(data or {}), "event": event,
                         "subtype": event.split(".", 1)[-1]},
            })

        async def on_identity(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({
                "type": "identity",
                "data": {**(data or {}), "event": event,
                         "subtype": event.split(".", 1)[-1]},
            })

        async def on_safety(event: str, data: dict[str, Any]) -> None:
            await self.broadcast({
                "type": "safety",
                "data": {**(data or {}), "event": event,
                         "subtype": event.split(".", 1)[-1]},
            })

        await event_bus.on("tick", on_tick)
        await event_bus.on("consciousness.thought", on_thought)
        await event_bus.on("consciousness.dream", on_dream)
        await event_bus.on("drive.threshold_crossed", on_drive_crossed)
        await event_bus.on("consciousness.message", on_message)
        await event_bus.on("consciousness.action", on_action)
        await event_bus.on("goal.*", on_goal)
        await event_bus.on("background.*", on_background)
        await event_bus.on("identity.*", on_identity)
        await event_bus.on("safety.*", on_safety)


# Global connection manager
manager = ConnectionManager()


@ws_router.websocket("/consciousness")
async def consciousness_stream(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time consciousness state streaming.

    Streams:
    - Full cognitive state on every tick
    - Drive threshold crossings
    - Thought events
    - Dream events
    - Chat responses
    - Goal events (spawned / selected / progress / status_changed)
    - Background-mind events (dream / consolidation / summary /
      identity_reflection / phase_failed) and identity mutations
    - Safety-rail events (rate_limited / kill_file)

    Receives:
    - Chat messages: {"type": "chat", "content": "..."}
    """
    prometheus = websocket.app.state.prometheus

    await manager.connect(websocket)

    # Register event handlers once (idempotent)
    if prometheus.event_bus:
        await manager.register_events_once(prometheus.event_bus)

    # Send initial state
    if prometheus.consciousness:
        state = prometheus.consciousness.get_state()
        await websocket.send_json({
            "type": "initial_state",
            "data": state.model_dump(),
        })

    try:
        while True:
            # Listen for incoming messages from the client
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
                msg_type = message.get("type", "")

                if msg_type == "chat" and prometheus.consciousness:
                    content = message.get("content", "")
                    role = message.get("role", "user")
                    if content:
                        await prometheus.consciousness.enqueue_message(role, content)
                        await websocket.send_json({
                            "type": "chat_ack",
                            "data": {"status": "queued", "content": content},
                        })

                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong"})

            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "data": {"message": "Invalid JSON"},
                })

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        logger.exception("WebSocket error")
        manager.disconnect(websocket)
