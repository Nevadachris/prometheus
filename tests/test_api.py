"""Tests for the API server, REST routes, and WebSocket endpoint."""

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from prometheus.config import PrometheusConfig
from prometheus.api.server import PrometheusApp, create_app
from prometheus.api.routes import router
from prometheus.api.websocket import ConnectionManager
from prometheus.core.consciousness import ConsciousnessLoop, ConsciousnessState
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.registry import ToolRegistry


def _collect_paths(routes: Any, prefix: str = "") -> list[str]:
    """Collect route paths, recursing into included routers.

    FastAPI >= 0.138 wraps `include_router` results in an `_IncludedRouter`
    object that has neither `.path` nor `.routes` directly: it exposes the
    underlying router via `original_router` and carries the mount prefix on
    `include_context.prefix`. This walks both the legacy (flattened) and new
    (nested) shapes so the assertions are version-independent.
    """
    paths: list[str] = []
    for route in routes:
        path = getattr(route, "path", None)
        if path is not None:
            paths.append(prefix + path)
        original = getattr(route, "original_router", None)
        if original is not None and getattr(original, "routes", None):
            sub_prefix = getattr(getattr(route, "include_context", None), "prefix", "")
            paths.extend(_collect_paths(original.routes, prefix + (sub_prefix or "")))
    return paths


# ── Mock LLM Provider ────────────────────────────────────────────────────────


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for API testing."""

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="Test thought from the entity.",
            model="mock-model",
            usage={"input_tokens": 10, "output_tokens": 20},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        return {"action_type": "wait", "reasoning": "Just observing"}

    async def close(self) -> None:
        pass


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def config() -> PrometheusConfig:
    return PrometheusConfig()


@pytest.fixture
def consciousness_loop(tmp_path: Path) -> ConsciousnessLoop:
    """Create a consciousness loop with mock LLM for testing."""
    config = PrometheusConfig()
    config.persistence.path = str(tmp_path / "self_state.json")
    config.goals.db_path = str(tmp_path / "goals.db")
    llm = MockLLMProvider()
    event_bus = EventBus(namespace="test")
    event_logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
    episodic = EpisodicMemory(
        db_path=str(tmp_path / "chroma"),
        collection_name="test_api",
    )
    semantic = SemanticMemory(db_path=str(tmp_path / "semantic.db"))
    registry = ToolRegistry()

    return ConsciousnessLoop(
        config=config,
        llm=llm,
        event_bus=event_bus,
        event_logger=event_logger,
        episodic_memory=episodic,
        semantic_memory=semantic,
        tool_registry=registry,
    )


@pytest.fixture
def app_with_consciousness(consciousness_loop: ConsciousnessLoop, config: PrometheusConfig) -> TestClient:
    """Create a test client with a pre-configured consciousness loop."""
    from fastapi import FastAPI
    from prometheus.api.routes import router
    from prometheus.api.websocket import ws_router

    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.include_router(ws_router, prefix="/ws")

    # Create a PrometheusApp-like object
    prometheus = MagicMock()
    prometheus.consciousness = consciousness_loop
    prometheus.event_bus = consciousness_loop._event_bus
    prometheus.config = config
    app.state.prometheus = prometheus

    return TestClient(app)


# ── Server Tests ─────────────────────────────────────────────────────────────


class TestCreateApp:
    """Tests for app creation."""

    def test_create_app_returns_fastapi(self, config: PrometheusConfig) -> None:
        from fastapi import FastAPI
        app = create_app(config)
        assert isinstance(app, FastAPI)

    def test_create_app_default_config(self) -> None:
        from fastapi import FastAPI
        app = create_app()
        assert isinstance(app, FastAPI)

    def test_app_has_routes(self, config: PrometheusConfig) -> None:
        app = create_app(config)
        paths = _collect_paths(app.routes)
        assert "/api/health" in paths
        assert "/api/state" in paths
        assert "/api/chat" in paths

    def test_app_has_websocket(self, config: PrometheusConfig) -> None:
        app = create_app(config)
        paths = _collect_paths(app.routes)
        assert "/ws/consciousness" in paths


# ── Route Tests ──────────────────────────────────────────────────────────────


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "prometheus"


class TestStateEndpoint:
    """Tests for the state endpoint."""

    def test_get_state(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/state")
        assert response.status_code == 200
        data = response.json()
        assert "tick_number" in data
        assert "drives" in data
        assert "emotions" in data
        assert "identity" in data

    def test_state_has_drive_values(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/state").json()
        assert "curiosity" in data["drives"]
        assert "social" in data["drives"]

    def test_state_has_emotion_values(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/state").json()
        assert "valence" in data["emotions"]
        assert "arousal" in data["emotions"]


class TestChatEndpoint:
    """Tests for the chat endpoint."""

    def test_send_chat(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.post(
            "/api/chat",
            json={"role": "user", "content": "Hello there!"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "queued"

    def test_send_chat_default_role(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.post(
            "/api/chat",
            json={"content": "Hi!"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "queued"


class TestDrivesEndpoint:
    """Tests for the drives endpoint."""

    def test_get_drives(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/drives")
        assert response.status_code == 200
        data = response.json()
        assert "drives" in data
        drives = data["drives"]
        assert "curiosity" in drives
        assert "value" in drives["curiosity"]
        assert "threshold" in drives["curiosity"]
        assert "is_active" in drives["curiosity"]
        assert "urgency" in drives["curiosity"]

    def test_drives_has_all_seven(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/drives").json()
        drives = data["drives"]
        expected = ["curiosity", "social", "competence", "autonomy", "novelty", "rest", "expression"]
        for name in expected:
            assert name in drives, f"Missing drive: {name}"


class TestEmotionsEndpoint:
    """Tests for the emotions endpoint."""

    def test_get_emotions(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/emotions")
        assert response.status_code == 200
        data = response.json()
        assert "dimensions" in data
        assert "discrete" in data
        assert "meta" in data
        assert "mood" in data

    def test_emotion_dimensions(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/emotions").json()
        dims = data["dimensions"]
        assert "valence" in dims
        assert "arousal" in dims
        assert "dominance" in dims

    def test_discrete_emotions(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/emotions").json()
        discrete = data["discrete"]
        expected = ["joy", "sadness", "anger", "fear", "surprise", "disgust",
                    "curiosity_affect", "contentment"]
        for name in expected:
            assert name in discrete, f"Missing emotion: {name}"


class TestMemoriesEndpoint:
    """Tests for the memories endpoint."""

    def test_get_memories_empty(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/memories")
        assert response.status_code == 200
        data = response.json()
        assert "memories" in data
        assert "count" in data

    def test_get_memories_with_limit(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/memories?limit=5")
        assert response.status_code == 200

    def test_get_memories_with_query(self, app_with_consciousness: TestClient) -> None:
        """The query path called EpisodicMemory.retrieve with a keyword it does
        not accept, so any search raised TypeError."""
        response = app_with_consciousness.get("/api/memories?query=curiosity&limit=3")
        assert response.status_code == 200
        assert "memories" in response.json()


class TestGoalEndpoints:
    """Tests for the goal endpoints, including the review-mode workflow."""

    def _seed_goal(self, client: TestClient, status: str = "pending"):
        from prometheus.core.goals import Goal

        loop = client.app.state.prometheus.consciousness
        goal = Goal(
            title="Reviewable goal",
            description="A goal awaiting operator review.",
            status=status,
            motivation={"curiosity": 0.8},
        )
        loop.goal_system.store.save(goal)
        return goal

    def test_list_goals_empty(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/goals")
        assert response.status_code == 200
        data = response.json()
        assert data["goals"] == []
        assert data["count"] == 0
        assert data["active_goal_id"] is None
        assert data["review_mode"] is False

    def test_list_goals_with_status_filter(self, app_with_consciousness: TestClient) -> None:
        self._seed_goal(app_with_consciousness, status="pending")
        self._seed_goal(app_with_consciousness, status="active")

        data = app_with_consciousness.get("/api/goals?status=pending").json()
        assert data["count"] == 1
        assert data["goals"][0]["status"] == "pending"

    def test_list_goals_rejects_bad_status(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/goals?status=bogus").json()
        assert "error" in data
        assert "valid_statuses" in data

    def test_get_goal_detail(self, app_with_consciousness: TestClient) -> None:
        goal = self._seed_goal(app_with_consciousness)
        data = app_with_consciousness.get(f"/api/goals/{goal.id}").json()
        assert data["goal"]["id"] == goal.id
        assert data["goal"]["description"] == goal.description
        assert "valence_history" in data["goal"]

    def test_get_goal_missing(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/goals/nope").json()
        assert "error" in data

    def test_approve_pending_goal(self, app_with_consciousness: TestClient) -> None:
        goal = self._seed_goal(app_with_consciousness, status="pending")
        response = app_with_consciousness.post(f"/api/goals/{goal.id}/approve")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["goal"]["status"] == "active"

    def test_reject_pending_goal(self, app_with_consciousness: TestClient) -> None:
        goal = self._seed_goal(app_with_consciousness, status="pending")
        data = app_with_consciousness.post(f"/api/goals/{goal.id}/reject").json()
        assert data["status"] == "ok"
        assert data["goal"]["status"] == "abandoned"

    def test_approve_non_pending_fails(self, app_with_consciousness: TestClient) -> None:
        goal = self._seed_goal(app_with_consciousness, status="active")
        data = app_with_consciousness.post(f"/api/goals/{goal.id}/approve").json()
        assert data["status"] == "error"

    def test_state_endpoint_exposes_active_goal(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/state").json()
        assert "active_goal_id" in data
        assert "active_goal_title" in data


class TestGoalPanelShape:
    """The Goals panel reads the listing — it has to carry the goal's content.

    `summary_dict` is the event shape (all counters, deliberately small);
    `panel_dict` is what the listing returns, and dropping a field here breaks
    the Observer silently.
    """

    def _rich_goal(self, client: TestClient):
        from prometheus.core.goals import (
            Goal, GoalStatus, NextAction, ProgressEntry, ValenceEntry,
        )

        loop = client.app.state.prometheus.consciousness
        goal = Goal(
            title="Map my own drive dynamics",
            description="Plot novelty against curiosity over a long run.",
            status=GoalStatus.ACTIVE,
            motivation={"curiosity": 0.8},
            open_questions=["Does novelty decay faster?", "Second", "Third", "Fourth"],
            next_actions=[NextAction(description="Plot the curves")],
            artifacts=["~/projects/drives/plot.py"],
            progress_log=[ProgressEntry(tick_number=12, note="wrote plot.py")],
            valence_history=[ValenceEntry(valence=0.1 * i) for i in range(25)],
            origin="llm_structured",
        )
        loop.goal_system.store.save(goal)
        return goal

    def test_listing_carries_content_and_valence_series(
        self, app_with_consciousness: TestClient,
    ) -> None:
        goal = self._rich_goal(app_with_consciousness)
        listed = app_with_consciousness.get("/api/goals").json()["goals"][0]

        assert listed["id"] == goal.id
        assert listed["description"].startswith("Plot novelty")
        assert listed["actions"] == ["Plot the curves"]
        assert listed["questions"][0] == "Does novelty decay faster?"
        assert listed["artifact_paths"] == ["~/projects/drives/plot.py"]
        assert listed["progress_recent"][0]["note"] == "wrote plot.py"
        assert len(listed["valence_series"]) == 20
        assert listed["origin"] == "llm_structured"

    def test_listing_keeps_the_summary_counters(
        self, app_with_consciousness: TestClient,
    ) -> None:
        self._rich_goal(app_with_consciousness)
        listed = app_with_consciousness.get("/api/goals").json()["goals"][0]

        # The counts `summary_dict` provides must survive alongside the content.
        assert listed["open_questions"] == 4
        assert listed["next_actions"] == 1
        assert listed["artifacts"] == 1
        assert "recent_valence" in listed

    def test_previews_are_bounded(self, app_with_consciousness: TestClient) -> None:
        self._rich_goal(app_with_consciousness)
        listed = app_with_consciousness.get("/api/goals").json()["goals"][0]
        assert len(listed["questions"]) == 3  # 4 open questions, 3 previewed


class TestPanelEventStreams:
    """Goal, background and identity events must reach the WebSocket.

    The Goals panel and the Background Mind feed are live, not polled: if these
    handlers stop being registered, both panels quietly go stale and nothing
    fails loudly.
    """

    async def _broadcasts(self, event: str, payload: dict[str, Any]) -> list[dict]:
        manager = ConnectionManager()
        bus = EventBus(namespace="panel-test")
        ws = AsyncMock()
        await manager.connect(ws)
        await manager.register_events_once(bus)
        await bus.emit(event, payload)
        return [call.args[0] for call in ws.send_json.call_args_list]

    @pytest.mark.asyncio
    async def test_goal_events_are_forwarded_with_their_subtype(self) -> None:
        sent = await self._broadcasts(
            "goal.status_changed",
            {"goal_id": "g1", "title": "A goal", "status": "paused", "reason": "frustration"},
        )
        assert len(sent) == 1
        assert sent[0]["type"] == "goal"
        assert sent[0]["data"]["subtype"] == "status_changed"
        assert sent[0]["data"]["goal_id"] == "g1"
        assert sent[0]["data"]["status"] == "paused"

    @pytest.mark.asyncio
    async def test_background_events_are_forwarded(self) -> None:
        sent = await self._broadcasts(
            "background.dream",
            {"cycle": 3, "origin": "llm_composed", "content": "a dream", "themes": ["x"]},
        )
        assert sent[0]["type"] == "background"
        assert sent[0]["data"]["subtype"] == "dream"
        assert sent[0]["data"]["origin"] == "llm_composed"

    @pytest.mark.asyncio
    async def test_identity_mutations_are_forwarded_with_their_evidence(self) -> None:
        sent = await self._broadcasts(
            "identity.trait_drifted",
            {"field": "openness", "before": 0.8, "after": 0.82,
             "episode_ids": ["ep1", "ep2"]},
        )
        assert sent[0]["type"] == "identity"
        assert sent[0]["data"]["subtype"] == "trait_drifted"
        assert sent[0]["data"]["episode_ids"] == ["ep1", "ep2"]

    @pytest.mark.asyncio
    async def test_safety_events_are_forwarded(self) -> None:
        sent = await self._broadcasts(
            "safety.rate_limited", {"suppressed_tool": "web_search"},
        )
        assert sent[0]["type"] == "safety"
        assert sent[0]["data"]["subtype"] == "rate_limited"

    @pytest.mark.asyncio
    async def test_tick_still_streams(self) -> None:
        """The new wildcards must not disturb the existing contract."""
        sent = await self._broadcasts("tick", {"tick_number": 4})
        assert sent[0]["type"] == "tick"


class TestIdentityEndpoint:
    """Tests for the identity endpoint."""

    def test_get_identity(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/identity")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Prometheus"
        assert "self_model" in data
        assert "personality_summary" in data
        assert "relationships" in data

    def test_identity_self_model(self, app_with_consciousness: TestClient) -> None:
        data = app_with_consciousness.get("/api/identity").json()
        model = data["self_model"]
        assert "openness" in model
        assert "conscientiousness" in model
        assert "values" in model
        assert "interests" in model


class TestConfigEndpoint:
    """Tests for the config update endpoint."""

    def test_update_drive_config(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.post(
            "/api/config",
            json={
                "section": "drives",
                "values": {"curiosity": {"threshold": 0.8}},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_update_consciousness_config(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.post(
            "/api/config",
            json={
                "section": "consciousness",
                "values": {"base_tick_rate": 3.0},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_update_unknown_section(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.post(
            "/api/config",
            json={"section": "nonexistent", "values": {}},
        )
        data = response.json()
        assert data["status"] == "error"


class TestToolsEndpoint:
    """Tests for the tools endpoint."""

    def test_get_tools(self, app_with_consciousness: TestClient) -> None:
        response = app_with_consciousness.get("/api/tools")
        assert response.status_code == 200
        data = response.json()
        assert "tools" in data
        assert "count" in data


# ── WebSocket Connection Manager Tests ───────────────────────────────────────


class TestConnectionManager:
    """Tests for the WebSocket connection manager."""

    def test_initial_state(self) -> None:
        mgr = ConnectionManager()
        assert mgr.connection_count == 0

    @pytest.mark.asyncio
    async def test_connect(self) -> None:
        mgr = ConnectionManager()
        ws = AsyncMock()
        await mgr.connect(ws)
        assert mgr.connection_count == 1
        ws.accept.assert_called_once()

    @pytest.mark.asyncio
    async def test_disconnect(self) -> None:
        mgr = ConnectionManager()
        ws = AsyncMock()
        await mgr.connect(ws)
        mgr.disconnect(ws)
        assert mgr.connection_count == 0

    @pytest.mark.asyncio
    async def test_disconnect_unknown(self) -> None:
        mgr = ConnectionManager()
        ws = AsyncMock()
        mgr.disconnect(ws)  # Should not raise
        assert mgr.connection_count == 0

    @pytest.mark.asyncio
    async def test_broadcast(self) -> None:
        mgr = ConnectionManager()
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        await mgr.connect(ws1)
        await mgr.connect(ws2)

        await mgr.broadcast({"type": "test", "data": {}})
        ws1.send_json.assert_called_once_with({"type": "test", "data": {}})
        ws2.send_json.assert_called_once_with({"type": "test", "data": {}})

    @pytest.mark.asyncio
    async def test_broadcast_removes_failed(self) -> None:
        mgr = ConnectionManager()
        ws_good = AsyncMock()
        ws_bad = AsyncMock()
        ws_bad.send_json.side_effect = Exception("Connection lost")
        await mgr.connect(ws_good)
        await mgr.connect(ws_bad)
        assert mgr.connection_count == 2

        await mgr.broadcast({"type": "test"})
        assert mgr.connection_count == 1


# ── WebSocket Integration Tests ──────────────────────────────────────────────


class TestWebSocketEndpoint:
    """Tests for the WebSocket endpoint."""

    def test_websocket_connect(self, app_with_consciousness: TestClient) -> None:
        with app_with_consciousness.websocket_connect("/ws/consciousness") as ws:
            # Should receive initial state
            data = ws.receive_json()
            assert data["type"] == "initial_state"
            assert "data" in data
            assert "tick_number" in data["data"]

    def test_websocket_chat_message(self, app_with_consciousness: TestClient) -> None:
        with app_with_consciousness.websocket_connect("/ws/consciousness") as ws:
            # Consume initial state
            ws.receive_json()

            # Send chat message
            ws.send_json({"type": "chat", "content": "Hello!"})
            response = ws.receive_json()
            assert response["type"] == "chat_ack"
            assert response["data"]["status"] == "queued"

    def test_websocket_ping(self, app_with_consciousness: TestClient) -> None:
        with app_with_consciousness.websocket_connect("/ws/consciousness") as ws:
            ws.receive_json()  # initial state
            ws.send_json({"type": "ping"})
            response = ws.receive_json()
            assert response["type"] == "pong"

    def test_websocket_invalid_json(self, app_with_consciousness: TestClient) -> None:
        with app_with_consciousness.websocket_connect("/ws/consciousness") as ws:
            ws.receive_json()  # initial state
            ws.send_text("not json at all")
            response = ws.receive_json()
            assert response["type"] == "error"


# ── PrometheusApp Tests ──────────────────────────────────────────────────────


class TestPrometheusApp:
    """Tests for the PrometheusApp wrapper."""

    def test_init(self, config: PrometheusConfig) -> None:
        prometheus = PrometheusApp(config)
        assert prometheus.config == config
        assert prometheus.consciousness is None
        assert prometheus.app is not None

    def test_app_has_cors(self, config: PrometheusConfig) -> None:
        prometheus = PrometheusApp(config)
        middleware_classes = [m.cls.__name__ for m in prometheus.app.user_middleware]
        assert "CORSMiddleware" in middleware_classes


# ── Exposure ─────────────────────────────────────────────────────────────────


class TestApiExposure:
    """The API is unauthenticated, so where it binds is a safety property.

    `POST /api/chat`, the goal approve/reject endpoints and `POST /api/config`
    all act on the running entity with no credential of any kind — hence the
    loopback default and the startup warning when it is overridden.
    """

    def test_default_bind_is_loopback(self) -> None:
        assert PrometheusConfig().server.host == "127.0.0.1"

    def test_unauthenticated_endpoints_have_no_dependencies(self) -> None:
        """Pins the fact the loopback default and three documents rest on.

        README, OPERATIONS.md §8 and `ServerConfig` all say these endpoints act
        on the entity with no credential. A session that adds auth must fail
        here and update those claims — and must add it to every acting route,
        not the one it happened to be looking at.
        """
        acting_paths = {"/chat", "/config", "/goals/{goal_id}/approve"}
        for route in router.routes:
            if getattr(route, "path", None) in acting_paths:
                assert route.dependencies == []

    @pytest.mark.parametrize("host", ["127.0.0.1", "127.0.1.5", "localhost", "::1"])
    def test_loopback_addresses(self, host: str) -> None:
        from prometheus.main import _is_loopback

        assert _is_loopback(host) is True

    @pytest.mark.parametrize(
        "host", ["0.0.0.0", "100.64.0.7", "192.168.1.20", "::", "", "prometheus-lxc"],
    )
    def test_non_loopback_addresses_warn(self, host: str) -> None:
        """Anything unparseable counts as exposed — a missed warning is worse."""
        from prometheus.main import _is_loopback

        assert _is_loopback(host) is False
