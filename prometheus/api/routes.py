"""REST API routes for Prometheus.

Endpoints:
- GET  /api/state         — Full cognitive state snapshot
- POST /api/chat          — Send a message to the entity
- GET  /api/memories      — Query episodic memories
- GET  /api/drives        — Current drive levels
- GET  /api/emotions      — Current emotional state
- GET  /api/identity      — Identity and personality info
- POST /api/config        — Update configuration at runtime
- GET  /api/health        — Health check
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter()


# ── Request / Response Models ────────────────────────────────────────────────


class ChatMessage(BaseModel):
    """Incoming chat message."""

    role: str = "user"
    content: str


class ChatResponse(BaseModel):
    """Chat response from the entity."""

    status: str = "queued"
    message: str = "Message received and queued for processing"


class ConfigUpdate(BaseModel):
    """Runtime configuration update."""

    section: str
    values: dict[str, Any]


class MemoryQuery(BaseModel):
    """Parameters for memory retrieval."""

    query: str = ""
    limit: int = 10


# ── Helper ───────────────────────────────────────────────────────────────────


def _get_prometheus(request: Request):
    """Get the PrometheusApp instance from request state."""
    return request.app.state.prometheus


# ── Routes ───────────────────────────────────────────────────────────────────


@router.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "prometheus"}


@router.get("/state")
async def get_state(request: Request) -> dict[str, Any]:
    """Get the full cognitive state snapshot."""
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}
    state = prometheus.consciousness.get_state()
    return state.model_dump()


@router.post("/chat")
async def send_chat(request: Request, message: ChatMessage) -> ChatResponse:
    """Send a message to the entity.

    The message is queued and will be processed on the next tick.
    """
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return ChatResponse(status="error", message="Consciousness loop not initialized")

    await prometheus.consciousness.enqueue_message(message.role, message.content)
    return ChatResponse(
        status="queued",
        message=f"Message from '{message.role}' queued for processing",
    )


@router.get("/drives")
async def get_drives(request: Request) -> dict[str, Any]:
    """Get current drive levels."""
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    drives = prometheus.consciousness._drives
    result = {}
    for name, drive in drives.drives.items():
        result[name] = {
            "value": drive.value,
            "threshold": drive.threshold,
            "decay_rate": drive.decay_rate,
            "is_active": drive.value >= drive.threshold,
            "urgency": drive.urgency,
        }
    return {"drives": result}


@router.get("/emotions")
async def get_emotions(request: Request) -> dict[str, Any]:
    """Get current emotional state."""
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    emotions = prometheus.consciousness._emotions
    return {
        "dimensions": {
            "valence": emotions.state.valence,
            "arousal": emotions.state.arousal,
            "dominance": emotions.state.dominance,
        },
        "discrete": {
            "joy": emotions.state.joy,
            "sadness": emotions.state.sadness,
            "anger": emotions.state.anger,
            "fear": emotions.state.fear,
            "surprise": emotions.state.surprise,
            "disgust": emotions.state.disgust,
            "curiosity_affect": emotions.state.curiosity_affect,
            "contentment": emotions.state.contentment,
        },
        "meta": {
            "stability": emotions.state.stability,
            "momentum": emotions.state.momentum,
        },
        "mood": emotions.get_mood_summary(),
    }


@router.get("/memories")
async def get_memories(
    request: Request, query: str = "", limit: int = 10,
) -> dict[str, Any]:
    """Query episodic memories.

    If no query is provided, returns the most recent memories.
    """
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    episodic = prometheus.consciousness._episodic
    if query:
        memories = await episodic.retrieve(query, n_results=limit)
    else:
        memories = await episodic.retrieve_recent(limit=limit)

    return {"memories": memories, "count": len(memories)}


@router.get("/identity")
async def get_identity(request: Request) -> dict[str, Any]:
    """Get identity and personality information."""
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    identity = prometheus.consciousness._identity
    return {
        "name": identity.name,
        "self_model": identity.get_self_model(),
        "personality_summary": identity.get_personality_summary(),
        "relationships": {
            eid: rel.model_dump()
            for eid, rel in identity.relationships.items()
        },
    }


@router.post("/config")
async def update_config(
    request: Request, update: ConfigUpdate,
) -> dict[str, Any]:
    """Update configuration at runtime.

    Supports updating drives, emotions, and consciousness config sections.
    """
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    section = update.section
    values = update.values

    if section == "drives":
        drives = prometheus.consciousness._drives
        for drive_name, drive_values in values.items():
            drive = drives.get_drive(drive_name)
            if drive and isinstance(drive_values, dict):
                if "threshold" in drive_values:
                    drive.threshold = float(drive_values["threshold"])
                if "decay_rate" in drive_values:
                    drive.decay_rate = float(drive_values["decay_rate"])
        return {"status": "ok", "updated": "drives"}

    elif section == "consciousness":
        config = prometheus.consciousness._consciousness_config
        for key, value in values.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return {"status": "ok", "updated": "consciousness"}

    else:
        return {"status": "error", "message": f"Unknown config section: {section}"}


@router.get("/tools")
async def get_tools(request: Request) -> dict[str, Any]:
    """List all registered tools."""
    prometheus = _get_prometheus(request)
    if prometheus.consciousness is None:
        return {"error": "Consciousness loop not initialized"}

    tools = prometheus.consciousness._tools.list()
    return {"tools": tools, "count": len(tools)}
