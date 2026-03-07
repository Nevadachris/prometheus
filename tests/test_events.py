"""Tests for the event bus and event logger."""

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger, CognitiveEvent


class TestEventBus:
    """Tests for the async pub/sub event bus."""

    @pytest.fixture
    def bus(self) -> EventBus:
        return EventBus(namespace="test")

    @pytest.mark.asyncio
    async def test_basic_subscribe_and_emit(self, bus: EventBus) -> None:
        received = []

        async def handler(event: str, data):
            received.append((event, data))

        await bus.on("test_event", handler)
        await bus.emit("test_event", {"key": "value"})

        assert len(received) == 1
        assert received[0] == ("test_event", {"key": "value"})

    @pytest.mark.asyncio
    async def test_multiple_handlers(self, bus: EventBus) -> None:
        count = {"value": 0}

        async def handler1(event, data):
            count["value"] += 1

        async def handler2(event, data):
            count["value"] += 10

        await bus.on("multi", handler1)
        await bus.on("multi", handler2)
        await bus.emit("multi", None)

        assert count["value"] == 11

    @pytest.mark.asyncio
    async def test_unsubscribe(self, bus: EventBus) -> None:
        received = []

        async def handler(event, data):
            received.append(data)

        await bus.on("unsub_test", handler)
        await bus.emit("unsub_test", "first")
        await bus.off("unsub_test", handler)
        await bus.emit("unsub_test", "second")

        assert received == ["first"]

    @pytest.mark.asyncio
    async def test_wildcard_handler(self, bus: EventBus) -> None:
        received = []

        async def handler(event, data):
            received.append(event)

        await bus.on("*", handler)
        await bus.emit("any_event", None)
        await bus.emit("another_event", None)

        assert "any_event" in received
        assert "another_event" in received

    @pytest.mark.asyncio
    async def test_namespace(self, bus: EventBus) -> None:
        assert bus.namespace == "test"

    @pytest.mark.asyncio
    async def test_handler_count(self, bus: EventBus) -> None:
        async def handler(event, data):
            pass

        assert bus.handler_count() == 0
        await bus.on("event1", handler)
        assert bus.handler_count("event1") == 1
        assert bus.handler_count("event2") == 0
        assert bus.handler_count() == 1

    @pytest.mark.asyncio
    async def test_handler_error_doesnt_crash(self, bus: EventBus) -> None:
        async def bad_handler(event, data):
            raise RuntimeError("Handler error")

        async def good_handler(event, data):
            pass

        await bus.on("error_test", bad_handler)
        await bus.on("error_test", good_handler)
        # Should not raise
        await bus.emit("error_test", None)

    @pytest.mark.asyncio
    async def test_clear(self, bus: EventBus) -> None:
        async def handler(event, data):
            pass

        await bus.on("event1", handler)
        await bus.on("event2", handler)
        assert bus.handler_count() == 2

        await bus.clear()
        assert bus.handler_count() == 0

    @pytest.mark.asyncio
    async def test_no_handlers_doesnt_crash(self, bus: EventBus) -> None:
        # Emitting with no handlers should not raise
        await bus.emit("no_one_listening", {"data": 42})

    @pytest.mark.asyncio
    async def test_namespaced_subscription(self, bus: EventBus) -> None:
        received = []

        async def handler(event, data):
            received.append(event)

        full_event = "test.my_event"
        await bus.on(full_event, handler)
        await bus.emit("my_event", None)

        assert "my_event" in received


class TestEventLogger:
    """Tests for the structured event logger."""

    @pytest.fixture
    def log_path(self, tmp_path: Path) -> str:
        return str(tmp_path / "test_events.jsonl")

    @pytest.fixture
    def logger(self, log_path: str) -> EventLogger:
        return EventLogger(log_path=log_path)

    @pytest.mark.asyncio
    async def test_log_event(self, logger: EventLogger, log_path: str) -> None:
        await logger.log(
            event_type="test.event",
            data={"key": "value"},
        )
        await logger.close()

        with open(log_path) as f:
            lines = f.readlines()

        assert len(lines) == 1
        event = json.loads(lines[0])
        assert event["event_type"] == "test.event"
        assert event["data"]["key"] == "value"
        assert "timestamp" in event

    @pytest.mark.asyncio
    async def test_log_multiple_events(self, logger: EventLogger, log_path: str) -> None:
        await logger.log(event_type="event.one", data={"n": 1})
        await logger.log(event_type="event.two", data={"n": 2})
        await logger.log(event_type="event.three", data={"n": 3})
        await logger.close()

        with open(log_path) as f:
            lines = f.readlines()

        assert len(lines) == 3

    @pytest.mark.asyncio
    async def test_log_with_state(self, logger: EventLogger, log_path: str) -> None:
        await logger.log(
            event_type="decision.made",
            state_before={"drives": {"curiosity": 0.8}},
            state_after={"drives": {"curiosity": 0.3}},
            trigger="curiosity_threshold",
            decision="web_search",
            outcome="found_article",
        )
        await logger.close()

        with open(log_path) as f:
            event = json.loads(f.readline())

        assert event["state_before"]["drives"]["curiosity"] == 0.8
        assert event["state_after"]["drives"]["curiosity"] == 0.3
        assert event["trigger"] == "curiosity_threshold"
        assert event["decision"] == "web_search"

    @pytest.mark.asyncio
    async def test_log_tick(self, logger: EventLogger, log_path: str) -> None:
        await logger.log_tick(
            tick_number=42,
            state={"drives": {}, "emotions": {}},
            thought="I wonder about things",
            action="wait",
        )
        await logger.close()

        with open(log_path) as f:
            event = json.loads(f.readline())

        assert event["event_type"] == "consciousness.tick"
        assert event["data"]["tick_number"] == 42
        assert event["data"]["thought"] == "I wonder about things"

    @pytest.mark.asyncio
    async def test_log_drive_event(self, logger: EventLogger, log_path: str) -> None:
        await logger.log_drive_event(
            drive_name="curiosity",
            event_subtype="threshold_crossed",
            value=0.75,
            threshold=0.7,
        )
        await logger.close()

        with open(log_path) as f:
            event = json.loads(f.readline())

        assert event["event_type"] == "drive.threshold_crossed"
        assert event["data"]["drive"] == "curiosity"
        assert event["data"]["value"] == 0.75

    @pytest.mark.asyncio
    async def test_creates_parent_directories(self, tmp_path: Path) -> None:
        log_path = str(tmp_path / "nested" / "deep" / "events.jsonl")
        logger = EventLogger(log_path=log_path)
        await logger.log(event_type="test", data={})
        await logger.close()
        assert Path(log_path).exists()


class TestCognitiveEvent:
    """Tests for the CognitiveEvent model."""

    def test_create_event(self) -> None:
        event = CognitiveEvent(event_type="test")
        assert event.event_type == "test"
        assert event.entity_id == "default"
        assert event.timestamp is not None

    def test_event_serialization(self) -> None:
        event = CognitiveEvent(
            event_type="drive.threshold_crossed",
            data={"drive": "curiosity", "value": 0.8},
            entity_id="prometheus-1",
        )
        json_str = event.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["event_type"] == "drive.threshold_crossed"
        assert parsed["data"]["drive"] == "curiosity"
