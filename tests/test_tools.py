"""Tests for the tool system — base, registry, and built-in tools."""

import os
from pathlib import Path
from typing import Any

import pytest

from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.file_system import FileReadTool, FileWriteTool
from prometheus.tools.journal import JournalTool
from prometheus.tools.code_executor import CodeExecutorTool
from prometheus.tools.api_caller import APICallerTool


# ── Test Tool Implementation ─────────────────────────────────────────────────


class MockTool(BaseTool):
    """A mock tool for testing."""

    @property
    def name(self) -> str:
        return "mock_tool"

    @property
    def description(self) -> str:
        return "A mock tool for testing"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "novelty"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        query = kwargs.get("query", "")
        return ToolResult(success=True, output=f"Mock result for: {query}")


class FailingTool(BaseTool):
    """A tool that always fails, for testing error handling."""

    @property
    def name(self) -> str:
        return "failing_tool"

    @property
    def description(self) -> str:
        return "Always fails"

    @property
    def drives(self) -> list[str]:
        return ["competence"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("Tool exploded!")


# ── ToolResult Tests ─────────────────────────────────────────────────────────


class TestToolResult:
    """Tests for ToolResult model."""

    def test_success_result(self) -> None:
        r = ToolResult(success=True, output="Hello")
        assert r.success
        assert r.output == "Hello"
        assert r.error is None

    def test_failure_result(self) -> None:
        r = ToolResult(success=False, error="Something went wrong")
        assert not r.success
        assert r.error == "Something went wrong"


# ── BaseTool Tests ───────────────────────────────────────────────────────────


class TestBaseTool:
    """Tests for BaseTool interface."""

    def test_tool_properties(self) -> None:
        tool = MockTool()
        assert tool.name == "mock_tool"
        assert tool.description == "A mock tool for testing"
        assert "curiosity" in tool.drives

    def test_to_dict(self) -> None:
        tool = MockTool()
        d = tool.to_dict()
        assert d["name"] == "mock_tool"
        assert d["description"] == "A mock tool for testing"
        assert "curiosity" in d["drives"]
        assert "parameters" in d

    @pytest.mark.asyncio
    async def test_execute(self) -> None:
        tool = MockTool()
        result = await tool.execute(query="test")
        assert result.success
        assert "test" in result.output


# ── ToolRegistry Tests ───────────────────────────────────────────────────────


class TestToolRegistry:
    """Tests for the tool registry."""

    @pytest.fixture
    def registry(self) -> ToolRegistry:
        return ToolRegistry()

    def test_register(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        assert registry.tool_count == 1
        assert "mock_tool" in registry.tool_names

    def test_register_duplicate_raises(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        with pytest.raises(ValueError, match="already registered"):
            registry.register(MockTool())

    def test_unregister(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        assert registry.unregister("mock_tool")
        assert registry.tool_count == 0

    def test_unregister_nonexistent(self, registry: ToolRegistry) -> None:
        assert not registry.unregister("nonexistent")

    def test_get(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        tool = registry.get("mock_tool")
        assert tool is not None
        assert tool.name == "mock_tool"

    def test_get_nonexistent(self, registry: ToolRegistry) -> None:
        assert registry.get("nonexistent") is None

    def test_list(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        tools = registry.list()
        assert len(tools) == 1
        assert tools[0]["name"] == "mock_tool"

    def test_list_for_drive(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        registry.register(FailingTool())
        curiosity_tools = registry.list_for_drive("curiosity")
        assert len(curiosity_tools) == 1
        assert curiosity_tools[0]["name"] == "mock_tool"

    @pytest.mark.asyncio
    async def test_execute(self, registry: ToolRegistry) -> None:
        registry.register(MockTool())
        result = await registry.execute("mock_tool", query="hello")
        assert result.success
        assert "hello" in result.output

    @pytest.mark.asyncio
    async def test_execute_nonexistent(self, registry: ToolRegistry) -> None:
        result = await registry.execute("nonexistent")
        assert not result.success
        assert "not found" in result.error

    @pytest.mark.asyncio
    async def test_execute_failing_tool(self, registry: ToolRegistry) -> None:
        registry.register(FailingTool())
        result = await registry.execute("failing_tool")
        assert not result.success
        assert "error" in result.error.lower()


# ── FileSystem Tool Tests ────────────────────────────────────────────────────


class TestFileReadTool:
    """Tests for the file read tool."""

    @pytest.fixture
    def tool(self, tmp_path: Path) -> FileReadTool:
        return FileReadTool(base_dir=str(tmp_path))

    @pytest.mark.asyncio
    async def test_read_file(self, tool: FileReadTool, tmp_path: Path) -> None:
        (tmp_path / "test.txt").write_text("Hello World")
        result = await tool.execute(path="test.txt")
        assert result.success
        assert result.output == "Hello World"

    @pytest.mark.asyncio
    async def test_read_nonexistent(self, tool: FileReadTool) -> None:
        result = await tool.execute(path="nonexistent.txt")
        assert not result.success
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_read_no_path(self, tool: FileReadTool) -> None:
        result = await tool.execute()
        assert not result.success

    @pytest.mark.asyncio
    async def test_path_traversal_blocked(self, tool: FileReadTool) -> None:
        result = await tool.execute(path="../../etc/passwd")
        assert not result.success
        assert "denied" in result.error.lower() or "not found" in result.error.lower()

    def test_tool_metadata(self, tool: FileReadTool) -> None:
        assert tool.name == "read_file"
        assert "curiosity" in tool.drives


class TestFileWriteTool:
    """Tests for the file write tool."""

    @pytest.fixture
    def tool(self, tmp_path: Path) -> FileWriteTool:
        return FileWriteTool(base_dir=str(tmp_path))

    @pytest.mark.asyncio
    async def test_write_file(self, tool: FileWriteTool, tmp_path: Path) -> None:
        result = await tool.execute(path="output.txt", content="Hello!")
        assert result.success
        assert (tmp_path / "output.txt").read_text() == "Hello!"

    @pytest.mark.asyncio
    async def test_write_creates_subdirs(self, tool: FileWriteTool, tmp_path: Path) -> None:
        result = await tool.execute(path="sub/dir/file.txt", content="Deep")
        assert result.success
        assert (tmp_path / "sub" / "dir" / "file.txt").read_text() == "Deep"

    @pytest.mark.asyncio
    async def test_write_no_path(self, tool: FileWriteTool) -> None:
        result = await tool.execute(content="Hello")
        assert not result.success

    @pytest.mark.asyncio
    async def test_path_traversal_blocked(self, tool: FileWriteTool) -> None:
        result = await tool.execute(path="../../evil.txt", content="bad")
        assert not result.success

    def test_tool_metadata(self, tool: FileWriteTool) -> None:
        assert tool.name == "write_file"
        assert "expression" in tool.drives


# ── Journal Tool Tests ───────────────────────────────────────────────────────


class TestJournalTool:
    """Tests for the journal tool."""

    @pytest.fixture
    def tool(self, tmp_path: Path) -> JournalTool:
        return JournalTool(journal_dir=str(tmp_path / "journal"))

    @pytest.mark.asyncio
    async def test_write_entry(self, tool: JournalTool) -> None:
        result = await tool.execute(entry="Today was interesting.", title="Day 1")
        assert result.success
        assert "Journal entry written" in result.output
        assert result.metadata["length"] > 0

    @pytest.mark.asyncio
    async def test_write_entry_no_title(self, tool: JournalTool) -> None:
        result = await tool.execute(entry="Just a thought.")
        assert result.success

    @pytest.mark.asyncio
    async def test_write_empty_entry(self, tool: JournalTool) -> None:
        result = await tool.execute(entry="")
        assert not result.success

    @pytest.mark.asyncio
    async def test_read_recent(self, tool: JournalTool) -> None:
        await tool.execute(entry="Entry 1")
        await tool.execute(entry="Entry 2")
        entries = await tool.read_recent(limit=5)
        assert len(entries) == 2

    def test_tool_metadata(self, tool: JournalTool) -> None:
        assert tool.name == "journal"
        assert "expression" in tool.drives
        assert "rest" in tool.drives


# ── Code Executor Tests ──────────────────────────────────────────────────────


class TestCodeExecutorTool:
    """Tests for the code executor tool."""

    @pytest.fixture
    def tool(self) -> CodeExecutorTool:
        return CodeExecutorTool(timeout=5.0)

    @pytest.mark.asyncio
    async def test_execute_simple_code(self, tool: CodeExecutorTool) -> None:
        result = await tool.execute(code="print('hello world')")
        assert result.success
        assert "hello world" in result.output

    @pytest.mark.asyncio
    async def test_execute_math(self, tool: CodeExecutorTool) -> None:
        result = await tool.execute(code="print(2 + 2)")
        assert result.success
        assert "4" in result.output

    @pytest.mark.asyncio
    async def test_execute_error(self, tool: CodeExecutorTool) -> None:
        result = await tool.execute(code="raise ValueError('oops')")
        assert not result.success
        assert "oops" in result.error

    @pytest.mark.asyncio
    async def test_execute_timeout(self) -> None:
        tool = CodeExecutorTool(timeout=1.0)
        result = await tool.execute(code="import time; time.sleep(10)")
        assert not result.success
        assert "timed out" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_no_code(self, tool: CodeExecutorTool) -> None:
        result = await tool.execute()
        assert not result.success

    def test_tool_metadata(self, tool: CodeExecutorTool) -> None:
        assert tool.name == "execute_code"
        assert "competence" in tool.drives
        assert "curiosity" in tool.drives


# ── API Caller Tool Tests ───────────────────────────────────────────────────


class TestAPICallerTool:
    """Tests for the API caller tool."""

    @pytest.fixture
    def tool(self) -> APICallerTool:
        return APICallerTool(timeout=5.0)

    @pytest.fixture
    def restricted_tool(self) -> APICallerTool:
        return APICallerTool(timeout=5.0, allowed_domains=["example.com"])

    @pytest.mark.asyncio
    async def test_execute_no_url(self, tool: APICallerTool) -> None:
        result = await tool.execute()
        assert not result.success

    @pytest.mark.asyncio
    async def test_execute_unsupported_method(self, tool: APICallerTool) -> None:
        result = await tool.execute(url="https://example.com", method="DELETE")
        assert not result.success
        assert "Unsupported" in result.error

    @pytest.mark.asyncio
    async def test_domain_restriction(self, restricted_tool: APICallerTool) -> None:
        result = await restricted_tool.execute(url="https://evil.com/api")
        assert not result.success
        assert "not allowed" in result.error

    @pytest.mark.asyncio
    async def test_domain_allowed(self, restricted_tool: APICallerTool) -> None:
        # This will likely fail to connect but should pass domain check
        result = await restricted_tool.execute(url="https://example.com/api")
        # Either succeeds or fails with connection error, not domain error
        if not result.success:
            assert "not allowed" not in result.error

    def test_tool_metadata(self, tool: APICallerTool) -> None:
        assert tool.name == "api_call"
        assert "curiosity" in tool.drives
        assert "competence" in tool.drives
