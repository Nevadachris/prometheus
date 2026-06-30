"""Tests for thought/chat tool-call syntax stripping (incl. local-model shapes)."""

from prometheus.core.thought import _strip_tool_call_syntax, _strip_balanced_tool_json


class TestStripBalancedToolJson:
    def test_strips_native_name_arguments(self) -> None:
        text = 'I should look around. {"name": "shell", "arguments": {"command": "ls ~/projects"}}'
        cleaned, tool = _strip_balanced_tool_json(text)
        assert "shell" == tool
        assert "{" not in cleaned
        assert "I should look around." in cleaned

    def test_strips_nested_arguments(self) -> None:
        text = 'thinking {"name": "write_file", "arguments": {"path": "a.md", "meta": {"k": "v"}}} done'
        cleaned, tool = _strip_balanced_tool_json(text)
        assert tool == "write_file"
        assert "{" not in cleaned
        assert "thinking" in cleaned and "done" in cleaned

    def test_leaves_plain_text_untouched(self) -> None:
        text = "Just a normal thought with no tool calls."
        cleaned, tool = _strip_balanced_tool_json(text)
        assert tool is None
        assert cleaned == text

    def test_keeps_non_tool_json(self) -> None:
        # A JSON-ish blob with no tool name or argument keys should survive.
        text = 'I noted {"mood": "calm"} today.'
        cleaned, tool = _strip_balanced_tool_json(text)
        assert tool is None
        assert "{" in cleaned


class TestStripToolCallSyntax:
    def test_strips_xml_and_detects_intent(self) -> None:
        text = "Let me check. <tool_use><shell>ls</shell></tool_use>"
        cleaned, tool = _strip_tool_call_syntax(text)
        assert tool == "shell"
        assert "<" not in cleaned
        assert "Let me check." in cleaned

    def test_strips_native_json_tool_call(self) -> None:
        text = 'Let me search. {"name": "web_search", "arguments": {"query": "ai consciousness"}}'
        cleaned, tool = _strip_tool_call_syntax(text)
        assert tool == "web_search"
        assert "{" not in cleaned
        assert "Let me search." in cleaned
