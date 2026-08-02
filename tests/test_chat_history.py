"""Tests for the rolling conversation transcript (Phase 6).

The baseline audit's finding: `ThoughtGenerator.generate_chat_response`
accepted a `conversation_history` parameter that no caller ever passed, so
every reply was written by an entity with no memory of the sentence before it.
These tests cover the wire that fixes it — the transcript itself, what reaches
the prompt, the configured bound, and the transcript surviving a restart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.decision import ActionType, Decision
from prometheus.core.self_state import SelfStateStore
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole
from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.registry import ToolRegistry


# ── Helpers ──────────────────────────────────────────────────────────────────


class RecordingLLM(LLMProvider):
    """Mock provider that keeps every message list it was asked to complete."""

    def __init__(self, reply: str = "That's a good question.") -> None:
        self.reply = reply
        self.calls: list[list[Message]] = []

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(content=self.reply, model="mock", usage={})

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(list(messages))
        return {"action_type": "wait", "reasoning": "waiting"}

    async def close(self) -> None:
        pass

    @property
    def last_chat_turns(self) -> list[tuple[str, str]]:
        """(role, content) of the most recent call, system prompt excluded."""
        if not self.calls:
            return []
        return [
            (m.role.value if hasattr(m.role, "value") else str(m.role), m.content)
            for m in self.calls[-1]
            if m.role != MessageRole.SYSTEM
        ]


def build_loop(
    tmp_path: Path,
    *,
    name: str = "chat",
    config: PrometheusConfig | None = None,
    llm: RecordingLLM | None = None,
) -> ConsciousnessLoop:
    """Build a loop wired entirely to tmp-dir storage."""
    config = config or PrometheusConfig()
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.goals.db_path = str(tmp_path / "goals.db")
    config.persistence.path = str(tmp_path / "self_state.json")
    config.background.enabled = False

    return ConsciousnessLoop(
        config=config,
        llm=llm or RecordingLLM(),
        event_bus=EventBus(namespace=f"test-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"), collection_name=f"test_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=ToolRegistry(),
    )


async def say(loop: ConsciousnessLoop, text: str) -> None:
    """Send the entity a message and let it answer on the next tick."""
    await loop.enqueue_message("user", text)
    await loop.tick()


# ── The transcript ───────────────────────────────────────────────────────────


class TestTranscript:
    """What the loop records as the conversation."""

    @pytest.mark.asyncio
    async def test_records_both_sides(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, llm=RecordingLLM("I like fractals."))
        await say(loop, "What are you working on?")

        turns = [(t.role, t.content) for t in loop.conversation]
        assert turns == [
            ("user", "What are you working on?"),
            ("assistant", "I like fractals."),
        ]

    @pytest.mark.asyncio
    async def test_turns_carry_tick_and_timestamp(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path)
        await say(loop, "Hello")

        for turn in loop.conversation:
            assert turn.timestamp > 0
            assert turn.tick >= 1

    @pytest.mark.asyncio
    async def test_autonomous_message_joins_the_transcript(self, tmp_path: Path) -> None:
        """A message the social drive started is part of the conversation too."""
        loop = build_loop(tmp_path)
        await loop._act(Decision(
            action_type=ActionType.MESSAGE,
            message="I found something you'd like.",
            reasoning="social drive",
        ))

        assert [t.role for t in loop.conversation] == ["assistant"]
        assert loop.conversation[0].content == "I found something you'd like."

    @pytest.mark.asyncio
    async def test_empty_messages_are_not_recorded(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path)
        loop._record_turn("user", "   ")
        loop._record_turn("assistant", "")
        assert loop.conversation == []

    @pytest.mark.asyncio
    async def test_unknown_roles_normalize_to_user(self, tmp_path: Path) -> None:
        """An operator's words must not be put in the entity's own mouth."""
        loop = build_loop(tmp_path)
        loop._record_turn("operator", "Ping.")
        loop._record_turn("entity", "Pong.")

        assert [t.role for t in loop.conversation] == ["user", "assistant"]

    @pytest.mark.asyncio
    async def test_transcript_is_trimmed_to_config(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.consciousness.chat_history_turns = 3
        loop = build_loop(tmp_path, config=config)

        for i in range(5):
            loop._record_turn("user", f"message {i}")

        assert len(loop.conversation) == 3
        assert loop.conversation[0].content == "message 2"

    @pytest.mark.asyncio
    async def test_zero_turns_disables_the_transcript(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        config.consciousness.chat_history_turns = 0
        llm = RecordingLLM()
        loop = build_loop(tmp_path, config=config, llm=llm)

        await say(loop, "First")
        await say(loop, "Second")

        assert loop.conversation == []
        # The reply still happens; it just carries no history.
        assert llm.last_chat_turns


# ── What reaches the prompt ──────────────────────────────────────────────────


class TestHistoryReachesThePrompt:
    """The transcript has to arrive at the LLM, not just be stored."""

    @pytest.mark.asyncio
    async def test_second_reply_sees_the_first_exchange(self, tmp_path: Path) -> None:
        llm = RecordingLLM("Fractals, mostly.")
        loop = build_loop(tmp_path, llm=llm)

        await say(loop, "What are you working on?")
        await say(loop, "Why that?")

        turns = llm.last_chat_turns
        assert ("user", "What are you working on?") in turns
        assert ("assistant", "Fractals, mostly.") in turns
        # The message being answered is last, and appears exactly once.
        assert "Why that?" in turns[-1][1]
        assert sum("Why that?" in content for _, content in turns) == 1

    @pytest.mark.asyncio
    async def test_history_is_ordered_oldest_first(self, tmp_path: Path) -> None:
        llm = RecordingLLM("Sure.")
        loop = build_loop(tmp_path, llm=llm)

        await say(loop, "One")
        await say(loop, "Two")
        await say(loop, "Three")

        contents = [content for _, content in llm.last_chat_turns]

        def position(needle: str) -> int:
            return next(i for i, c in enumerate(contents) if needle in c)

        # "Three" is the message being answered, so it rides inside the final
        # user block rather than being a history turn of its own.
        assert position("One") < position("Two") < position("Three")

    @pytest.mark.asyncio
    async def test_first_message_has_no_history(self, tmp_path: Path) -> None:
        llm = RecordingLLM()
        loop = build_loop(tmp_path, llm=llm)

        await say(loop, "Hello there")

        assert len(llm.last_chat_turns) == 1
        assert "Hello there" in llm.last_chat_turns[0][1]

    @pytest.mark.asyncio
    async def test_newest_message_is_answered_and_earlier_ones_kept(
        self, tmp_path: Path,
    ) -> None:
        """Two messages in one tick: the second is answered, the first is context."""
        llm = RecordingLLM()
        loop = build_loop(tmp_path, llm=llm)

        await loop.enqueue_message("user", "Actually, ignore that.")
        await loop.enqueue_message("user", "What is your current goal?")
        await loop.tick()

        turns = llm.last_chat_turns
        assert "What is your current goal?" in turns[-1][1]
        assert ("user", "Actually, ignore that.") in turns
        assert [t.content for t in loop.conversation][:2] == [
            "Actually, ignore that.",
            "What is your current goal?",
        ]


# ── Prompt builder ───────────────────────────────────────────────────────────


class TestPromptBuilderHistory:
    """The builder's half of the contract."""

    def test_history_becomes_alternating_messages(self) -> None:
        builder = PromptBuilder()
        messages = builder.build_chat_response_prompt(
            CognitiveContext(),
            "And now?",
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
        )
        assert [m.role for m in messages] == [
            MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER,
        ]

    def test_max_history_turns_caps_the_prompt(self) -> None:
        builder = PromptBuilder()
        history = [{"role": "user", "content": f"m{i}"} for i in range(10)]
        messages = builder.build_chat_response_prompt(
            CognitiveContext(), "latest", history, max_history_turns=2,
        )
        contents = [m.content for m in messages]
        assert "m9" in contents and "m8" in contents
        assert "m7" not in contents

    def test_no_cap_sends_every_turn(self) -> None:
        builder = PromptBuilder()
        history = [{"role": "user", "content": f"m{i}"} for i in range(30)]
        messages = builder.build_chat_response_prompt(
            CognitiveContext(), "latest", history,
        )
        assert len(messages) == 32  # system + 30 history + the new message

    def test_zero_cap_sends_no_history(self) -> None:
        builder = PromptBuilder()
        messages = builder.build_chat_response_prompt(
            CognitiveContext(),
            "latest",
            [{"role": "user", "content": "old"}],
            max_history_turns=0,
        )
        assert len(messages) == 2


# ── Continuity ───────────────────────────────────────────────────────────────


class TestTranscriptSurvivesRestart:
    """Signature #2: a conversation the entity forgets on restart is not continuity."""

    @pytest.mark.asyncio
    async def test_conversation_is_restored_from_the_snapshot(
        self, tmp_path: Path,
    ) -> None:
        config = PrometheusConfig()
        writer = build_loop(tmp_path, name="w", config=config, llm=RecordingLLM("Fractals."))
        await say(writer, "What are you working on?")
        assert await writer.snapshot_self_state(reason="manual") is True

        llm = RecordingLLM("Because they're endless.")
        reader = build_loop(tmp_path, name="r", config=config, llm=llm)
        await reader.restore_self_state()

        assert [t.content for t in reader.conversation] == [
            "What are you working on?", "Fractals.",
        ]

        await say(reader, "Why that?")
        turns = llm.last_chat_turns
        assert ("user", "What are you working on?") in turns
        assert ("assistant", "Fractals.") in turns

    @pytest.mark.asyncio
    async def test_snapshot_carries_the_transcript(self, tmp_path: Path) -> None:
        config = PrometheusConfig()
        loop = build_loop(tmp_path, config=config, llm=RecordingLLM("Hi back."))
        await say(loop, "Hi")
        await loop.snapshot_self_state(reason="manual")

        snapshot = SelfStateStore(config.persistence.path).load()
        assert [t.content for t in snapshot.loop.conversation] == ["Hi", "Hi back."]

    @pytest.mark.asyncio
    async def test_older_snapshots_restore_without_a_transcript(
        self, tmp_path: Path,
    ) -> None:
        """Phase-1..5 snapshots have no `conversation` key at all."""
        config = PrometheusConfig()
        writer = build_loop(tmp_path, name="old", config=config)
        await writer.snapshot_self_state(reason="manual")

        path = Path(config.persistence.path)
        raw = json.loads(path.read_text())
        raw["loop"].pop("conversation", None)
        path.write_text(json.dumps(raw))

        reader = build_loop(tmp_path, name="old2", config=config)
        assert await reader.restore_self_state() is True
        assert reader.conversation == []

    @pytest.mark.asyncio
    async def test_restore_applies_the_current_bound(self, tmp_path: Path) -> None:
        """Lowering the knob takes effect on the next boot, not eventually."""
        config = PrometheusConfig()
        writer = build_loop(tmp_path, name="bound", config=config)
        for i in range(6):
            writer._record_turn("user", f"m{i}")
        await writer.snapshot_self_state(reason="manual")

        tighter = PrometheusConfig()
        tighter.consciousness.chat_history_turns = 2
        reader = build_loop(tmp_path, name="bound2", config=tighter)
        await reader.restore_self_state()

        assert [t.content for t in reader.conversation] == ["m4", "m5"]
