"""Tests for decision parsing robustness against local-model output shapes."""

from unittest.mock import MagicMock

from prometheus.core.decision import (
    ActionType,
    DecisionEngine,
    _extract_json_object,
)


def _engine() -> DecisionEngine:
    # The parsing methods under test do not call the LLM.
    return DecisionEngine(llm=MagicMock())


TOOLS = [
    {"name": "shell", "drives": ["competence"], "parameters": {"required": ["command"]}},
    {"name": "web_search", "drives": ["curiosity"], "parameters": {"required": ["query"]}},
]


class TestExtractJsonObject:
    def test_extracts_nested_object(self) -> None:
        text = 'prefix {"action_type": "tool_use", "tool_args": {"command": "ls"}} suffix'
        extracted = _extract_json_object(text)
        assert extracted == '{"action_type": "tool_use", "tool_args": {"command": "ls"}}'

    def test_ignores_braces_in_strings(self) -> None:
        text = '{"reasoning": "use { and } chars", "action_type": "wait"}'
        extracted = _extract_json_object(text)
        assert extracted == text

    def test_returns_none_when_no_object(self) -> None:
        assert _extract_json_object("no json here") is None


class TestNormalizeToolCallShape:
    def test_passthrough_app_shape(self) -> None:
        result = {"action_type": "wait", "reasoning": "x"}
        assert DecisionEngine._normalize_tool_call_shape(result) is result

    def test_flat_name_arguments(self) -> None:
        result = {"name": "shell", "arguments": {"command": "ls"}}
        norm = DecisionEngine._normalize_tool_call_shape(result)
        assert norm["action_type"] == ActionType.TOOL_USE
        assert norm["tool_name"] == "shell"
        assert norm["tool_args"] == {"command": "ls"}

    def test_wrapped_tool_calls(self) -> None:
        result = {"tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "x"}}}]}
        norm = DecisionEngine._normalize_tool_call_shape(result)
        assert norm["tool_name"] == "web_search"
        assert norm["tool_args"] == {"query": "x"}

    def test_stringified_arguments(self) -> None:
        result = {"name": "shell", "arguments": '{"command": "ls"}'}
        norm = DecisionEngine._normalize_tool_call_shape(result)
        assert norm["tool_args"] == {"command": "ls"}


class TestParseDecision:
    def test_parse_decision_normalizes_native_shape(self) -> None:
        engine = _engine()
        decision = engine._parse_decision(
            {"name": "shell", "arguments": {"command": "ls"}}, TOOLS, None,
        )
        assert decision.action_type == ActionType.TOOL_USE
        assert decision.tool_name == "shell"
        assert decision.tool_args == {"command": "ls"}


class TestFreeformFallback:
    def test_freeform_recovers_nested_tool_args(self) -> None:
        # The old flat regex could not match a nested tool_args object and would
        # silently fall through to WAIT. This must now recover the tool call.
        engine = _engine()
        text = 'Sure, here goes: {"action_type": "tool_use", "tool_name": "shell", "tool_args": {"command": "ls -la"}}'
        decision = engine._parse_freeform_decision(text, TOOLS, None)
        assert decision.action_type == ActionType.TOOL_USE
        assert decision.tool_name == "shell"
        assert decision.tool_args == {"command": "ls -la"}

    def test_freeform_recovers_qwen_native_shape(self) -> None:
        engine = _engine()
        text = 'I will run {"name": "web_search", "arguments": {"query": "ai news"}}'
        decision = engine._parse_freeform_decision(text, TOOLS, None)
        assert decision.action_type == ActionType.TOOL_USE
        assert decision.tool_name == "web_search"
        assert decision.tool_args == {"query": "ai news"}
