"""Tests for Build Plan 2 Phase A — hardening the field fixes.

Four fixes were pushed live from the deployment under time pressure, with no
tests, after runs 001–003 showed the entity searching 37 times without ever
reading a page. This module is the coverage they shipped without, plus the two
defects the phase adds:

1. `web_search` imports `ddgs` (the `duckduckgo_search` package was renamed) —
   and the dependency the project *declares* names the same package.
2. An empty result set is a FAILURE with an error that says to change the
   query — on all three providers, not two.
3. Formatted results end with a "fetch one of these URLs next" instruction.
4. The decision prompt carries a "WHAT JUST HAPPENED" block when last-action
   state exists, and no block on the first tick of a cold boot.
5. `code_executor` spawns `sys.executable`, never a bare "python" — the bare
   name did not exist in the Debian 12 LXC and every execution failed with
   Errno 2 for an entire run.
6. A `web_fetch` that fails enters the existing failed-action memory keyed by
   its normalized URL, so the entity is warned about the dead page, the loop
   refuses to re-fetch it inside the block window, and the circuit breaker
   cannot force one either.
"""

import ast
import re
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from prometheus.analysis import analyze_events
from prometheus.config import PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.decision import ActionType, Decision
from prometheus.core.drives import DriveSystem
from prometheus.core.self_state import LoopSnapshot, SelfStateStore
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm.base import LLMProvider, LLMResponse, Message
from prometheus.llm.prompt_builder import CognitiveContext, PromptBuilder
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.code_executor import CodeExecutorTool
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.web_fetch import WebFetchTool, normalize_url
from prometheus.tools.web_search import (
    DDG_LIBRARY_PACKAGE,
    FETCH_NEXT_HINT,
    WebSearchTool,
    no_results,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "prometheus" / "tools"


# ── Mocks and helpers ────────────────────────────────────────────────────────


class FakeDDGS:
    """Stand-in for `ddgs.DDGS`, installed into `sys.modules` by the tests.

    Because `web_search` imports the library by name inside the search
    function, installing this under `ddgs` also *proves* the import name: a
    module that still imported `duckduckgo_search` would never see it.
    """

    results: list[dict[str, str]] = []
    queries: list[str] = []

    def __enter__(self) -> "FakeDDGS":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def text(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        FakeDDGS.queries.append(query)
        return list(FakeDDGS.results)


@pytest.fixture
def fake_ddgs(monkeypatch: pytest.MonkeyPatch) -> type[FakeDDGS]:
    FakeDDGS.results = []
    FakeDDGS.queries = []
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    return FakeDDGS


def json_response(url: str, payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload, request=httpx.Request("GET", url))


class DecidingLLM(LLMProvider):
    """Mock mind that keeps choosing one tool call, tick after tick."""

    def __init__(self, tool_name: str, tool_args: dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.decision_calls = 0

    async def generate(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="That page looked useful. I should read it.",
            model="mock-model",
            usage={"input_tokens": 4, "output_tokens": 8},
        )

    async def generate_structured(
        self, messages: list[Message], schema: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        if "title" in schema.get("properties", {}):
            raise RuntimeError("no goal spawning in these tests")
        self.decision_calls += 1
        return {
            "action_type": "tool_use",
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args),
            "reasoning": "Curiosity wants that page",
        }

    async def close(self) -> None:
        pass


class RecordingFetchTool(BaseTool):
    """A web_fetch that records every call and fails with a chosen error."""

    def __init__(self, error: str | None = "HTTP 403 error fetching the page") -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return "Fetch a page"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "competence", "novelty"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        if self.error is not None:
            return ToolResult(
                success=False,
                error=self.error,
                metadata={"url": kwargs.get("url", ""), "failure": "http_status"},
            )
        return ToolResult(
            success=True, output="A page full of words.",
            metadata={"url": kwargs.get("url", ""), "chars": 400},
        )


class NamedTool(BaseTool):
    """Minimal recording tool under an arbitrary name."""

    def __init__(self, tool_name: str) -> None:
        self._name = tool_name
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Mock {self._name}"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "novelty"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="ok", metadata={"count": 3})


def build_loop(
    tmp_path: Path,
    *,
    name: str,
    llm: LLMProvider | None = None,
    tools: list[BaseTool] | None = None,
    config: PrometheusConfig | None = None,
) -> ConsciousnessLoop:
    """A consciousness loop on tmp-dir storage."""
    config = config or PrometheusConfig()
    config.persistence.path = str(tmp_path / f"self_state-{name}.json")
    config.goals.db_path = str(tmp_path / f"goals-{name}.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    config.background.enabled = False

    registry = ToolRegistry()
    for tool in tools if tools is not None else [RecordingFetchTool()]:
        registry.register(tool)

    return ConsciousnessLoop(
        config=config,
        llm=llm or DecidingLLM("web_fetch", {"url": "https://example.com/a"}),
        event_bus=EventBus(namespace=f"test-phase-a-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"),
            collection_name=f"phase_a_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


def subprocess_targets(source: str) -> list[ast.expr]:
    """Every first argument handed to a subprocess-spawning call."""
    spawners = {
        "create_subprocess_exec", "create_subprocess_shell",
        "run", "Popen", "call", "check_call", "check_output",
    }
    targets: list[ast.expr] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in spawners:
            root = func.value
            # `subprocess.run` / `asyncio.create_subprocess_exec` only — not
            # an unrelated `self.run(...)` or `registry.call(...)`.
            if isinstance(root, ast.Name) and root.id not in ("asyncio", "subprocess"):
                continue
            if node.args:
                targets.append(node.args[0])
    return targets


def is_bare_python(node: ast.expr) -> bool:
    """Whether a spawn target is a hardcoded python interpreter name."""
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    return Path(node.value).name.lower().startswith("python")


# ── Fix 1: the ddgs import path ──────────────────────────────────────────────


class TestDDGSImportPath:
    """`duckduckgo_search` was renamed to `ddgs`; both halves must agree."""

    @pytest.fixture
    def source(self) -> str:
        return (TOOLS_DIR / "web_search.py").read_text()

    def test_the_library_is_imported_as_ddgs(self, source: str) -> None:
        imports = [
            node.module
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.ImportFrom)
        ]
        assert DDG_LIBRARY_PACKAGE in imports

    def test_the_old_package_name_is_not_imported(self, source: str) -> None:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "duckduckgo_search"
            if isinstance(node, ast.Import):
                assert all(a.name != "duckduckgo_search" for a in node.names)

    def test_the_import_is_exercised_at_runtime(self, fake_ddgs: type[FakeDDGS]) -> None:
        """A module importing the old name would never see this fake."""
        fake_ddgs.results = [{"title": "T", "href": "https://x.test/a", "body": "B"}]
        tool = WebSearchTool()
        result = pytest.importorskip("asyncio").run(tool._ddg_search("tide tables"))
        assert result.success
        assert fake_ddgs.queries == ["tide tables"]

    def test_the_declared_dependency_names_the_imported_package(self) -> None:
        """A fresh clone must install the package the code imports.

        The field fix changed the import and left `pyproject.toml` declaring
        `duckduckgo-search`, so every install produced a tree where the
        library provider raised ImportError and the tool degraded silently to
        the instant-answer API.
        """
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        names = {
            re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower().replace("_", "-")
            for requirement in pyproject["project"]["dependencies"]
        }
        assert DDG_LIBRARY_PACKAGE.replace("_", "-") in names
        assert "duckduckgo-search" not in names


# ── Fix 2: an empty search is a failure ──────────────────────────────────────


class TestEmptySearchIsAFailure:
    """Nothing found is a failure the entity can act on, on every provider.

    Returning `success=True` with "no results found" prose was measured
    feeding curiosity with a non-answer, and the same query was repeated for
    dozens of ticks because nothing said it had not worked.
    """

    @pytest.mark.asyncio
    async def test_brave_empty_results_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def empty(*args: Any, **kwargs: Any) -> httpx.Response:
            return json_response("https://api.search.brave.com/x", {"web": {"results": []}})

        monkeypatch.setattr(httpx.AsyncClient, "get", empty)
        result = await WebSearchTool(brave_api_key="k")._brave_search("obscure thing")

        assert not result.success
        assert "DIFFERENT" in result.error
        assert result.output == ""
        assert result.metadata["count"] == 0

    @pytest.mark.asyncio
    async def test_ddg_library_empty_results_fail(self, fake_ddgs: type[FakeDDGS]) -> None:
        fake_ddgs.results = []
        result = await WebSearchTool()._ddg_search("obscure thing")

        assert not result.success
        assert "DIFFERENT" in result.error
        assert result.output == ""
        assert result.metadata["count"] == 0

    @pytest.mark.asyncio
    async def test_instant_answer_empty_results_fail(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The last-resort provider answers to the same contract.

        This one was missed by the field fix: two providers were corrected and
        the third still reported an empty answer as a successful search.
        """
        async def empty(*args: Any, **kwargs: Any) -> httpx.Response:
            return json_response(
                "https://api.duckduckgo.com/",
                {"AbstractText": "", "RelatedTopics": []},
            )

        monkeypatch.setattr(httpx.AsyncClient, "get", empty)
        result = await WebSearchTool()._ddg_instant_answer("obscure thing")

        assert not result.success
        assert "DIFFERENT" in result.error
        assert result.metadata["count"] == 0

    def test_the_contract_is_defined_once(self) -> None:
        """One `no_results`, not one copy per provider that can drift."""
        source = (TOOLS_DIR / "web_search.py").read_text()
        assert source.count("No results found") == 1

    def test_every_provider_reports_its_own_source(self) -> None:
        for source_name in ("brave", "duckduckgo", "duckduckgo_instant"):
            assert no_results("q", source_name).metadata["source"] == source_name

    def test_a_failed_search_satisfies_no_drives(self, tmp_path: Path) -> None:
        """The reason the contract matters: an empty answer must not pay."""
        loop = build_loop(tmp_path, name="nodrive")
        curiosity = loop._drives.get_drive("curiosity")
        curiosity.set_value(0.9)
        before = curiosity.value

        loop._satisfy_tool_drives("web_search", no_results("obscure thing", "brave"))

        assert curiosity.value == before


# ── Fix 3: results say to fetch one of the URLs next ─────────────────────────


class TestFetchNextHint:
    """Search returns titles and snippets, which read like knowledge."""

    RESULTS = [
        {"title": "Tide tables", "url": "https://x.test/a", "description": "About tides"},
        {"title": "Moon phases", "url": "https://x.test/b", "description": "About moons"},
    ]

    def test_formatted_results_carry_the_hint(self) -> None:
        formatted = WebSearchTool._format_results("tides", self.RESULTS)
        assert FETCH_NEXT_HINT in formatted
        assert "web_fetch" in formatted

    def test_the_hint_appears_once_per_result_set(self) -> None:
        formatted = WebSearchTool._format_results("tides", self.RESULTS)
        assert formatted.count("NEXT STEP:") == 1

    def test_the_hint_comes_after_the_urls(self) -> None:
        """It has to be the last thing read, not buried above the results."""
        formatted = WebSearchTool._format_results("tides", self.RESULTS)
        assert formatted.index("https://x.test/b") < formatted.index(FETCH_NEXT_HINT)
        assert formatted.rstrip().endswith(FETCH_NEXT_HINT)

    @pytest.mark.asyncio
    async def test_a_successful_search_delivers_the_hint(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def hit(*args: Any, **kwargs: Any) -> httpx.Response:
            return json_response(
                "https://api.search.brave.com/x",
                {"web": {"results": [
                    {"title": "Tide tables", "url": "https://x.test/a",
                     "description": "About tides"},
                ]}},
            )

        monkeypatch.setattr(httpx.AsyncClient, "get", hit)
        result = await WebSearchTool(brave_api_key="k")._brave_search("tides")

        assert result.success
        assert FETCH_NEXT_HINT in result.output


# ── Fix 4: the WHAT JUST HAPPENED block ──────────────────────────────────────


class TestWhatJustHappenedBlock:
    """The decision prompt shows the previous action's outcome."""

    TOOLS = [{"name": "web_fetch", "description": "Fetch a page", "drives": ["curiosity"]}]

    def prompt_text(self, **context_keys: Any) -> str:
        messages = PromptBuilder().build_decision_prompt(
            CognitiveContext(
                identity={"name": "Prometheus"},
                emotions={"valence": 0.1, "arousal": 0.4, "dominance": 0.5},
                drives={"curiosity": 0.8},
                **context_keys,
            ),
            thought="I wonder what that page said.",
            available_tools=self.TOOLS,
        )
        return messages[-1].content

    def test_absent_on_the_first_tick(self) -> None:
        """A cold boot has no previous action, so there is nothing to react to."""
        assert "WHAT JUST HAPPENED" not in self.prompt_text()

    def test_present_when_last_action_state_exists(self) -> None:
        text = self.prompt_text(
            last_tool_name="web_search",
            last_action_result="1. Tide tables https://x.test/a",
        )
        assert "WHAT JUST HAPPENED" in text
        assert "web_search" in text
        assert "https://x.test/a" in text

    def test_absent_when_only_the_tool_is_known(self) -> None:
        assert "WHAT JUST HAPPENED" not in self.prompt_text(last_tool_name="web_search")

    def test_absent_when_only_the_result_is_known(self) -> None:
        assert "WHAT JUST HAPPENED" not in self.prompt_text(last_action_result="stuff")

    def test_a_long_result_is_truncated(self) -> None:
        text = self.prompt_text(
            last_tool_name="web_fetch", last_action_result="x" * 5000,
        )
        assert "x" * 1200 in text
        assert "x" * 1300 not in text

    def test_it_appears_once(self) -> None:
        text = self.prompt_text(
            last_tool_name="web_fetch", last_action_result="a page",
        )
        assert text.count("WHAT JUST HAPPENED") == 1

    @pytest.mark.asyncio
    async def test_the_loop_feeds_the_block(self, tmp_path: Path) -> None:
        """End to end: a tick's action becomes the next tick's context."""
        loop = build_loop(tmp_path, name="whatjust")
        assert "last_tool_name" in loop._build_cognitive_context([])
        assert loop._build_cognitive_context([])["last_tool_name"] is None

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        context = loop._build_cognitive_context([])
        assert context["last_tool_name"] == "web_fetch"
        assert context["last_action_result"]
        messages = PromptBuilder().build_decision_prompt(
            context, thought="now what", available_tools=self.TOOLS,
        )
        assert "WHAT JUST HAPPENED" in messages[-1].content

    @pytest.mark.asyncio
    async def test_the_block_survives_a_restart(self, tmp_path: Path) -> None:
        """`last_action_result` was persisted and its tool was not, so the
        block silently vanished on the first tick after every reboot."""
        store = SelfStateStore(str(tmp_path / "state.json"))
        first = build_loop(tmp_path, name="restart-a")
        first._drives.get_drive("curiosity").set_value(0.95)
        await first.tick()
        first._self_state_store = store
        assert await first.snapshot_self_state(reason="manual")

        second = build_loop(tmp_path, name="restart-b")
        second._self_state_store = store
        assert await second.restore_self_state()

        context = second._build_cognitive_context([])
        assert context["last_tool_name"] == "web_fetch"
        assert context["last_action_result"]

    def test_older_snapshots_restore_without_the_field(self) -> None:
        """Phase-1..6 snapshots have no `last_tool_name`; they must still load."""
        snapshot = LoopSnapshot.model_validate({
            "ticks_since_action": 2,
            "last_action_result": "Error: something",
        })
        assert snapshot.last_tool_name is None


# ── Fix 5: no bare "python" subprocess target ────────────────────────────────


class TestCodeExecutorInterpreter:
    """The Debian 12 LXC has no `python` on PATH; `sys.executable` always is."""

    def test_no_bare_python_target_in_the_module(self) -> None:
        source = (TOOLS_DIR / "code_executor.py").read_text()
        targets = subprocess_targets(source)
        assert targets, "the module should still spawn a subprocess"
        assert not any(is_bare_python(t) for t in targets)

    def test_no_tool_spawns_a_bare_python(self) -> None:
        """The done-when condition, over the whole tools package.

        `shell.py` matches the *text* "python -c" when routing the entity's own
        command over SSH — that is a string it inspects, not a process it
        starts, which is why this asserts on spawn targets rather than on the
        substring.
        """
        offenders = [
            module.name
            for module in sorted(TOOLS_DIR.glob("*.py"))
            for target in subprocess_targets(module.read_text())
            if is_bare_python(target)
        ]
        assert offenders == []

    @pytest.mark.asyncio
    async def test_it_spawns_this_interpreter(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        spawned: list[tuple[Any, ...]] = []
        real = __import__("asyncio").create_subprocess_exec

        async def capture(*args: Any, **kwargs: Any) -> Any:
            spawned.append(args)
            return await real(*args, **kwargs)

        monkeypatch.setattr("asyncio.create_subprocess_exec", capture)
        result = await CodeExecutorTool(timeout=30.0).execute(code="print('hi')")

        assert result.success
        assert spawned[0][0] == sys.executable

    @pytest.mark.asyncio
    async def test_code_still_runs(self) -> None:
        """The fix is worthless if execution itself broke."""
        result = await CodeExecutorTool(timeout=30.0).execute(
            code="import sys; print(sys.version_info[0])",
        )
        assert result.success
        assert "3" in result.output

    def test_an_empty_sys_executable_degrades_to_a_name(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A frozen interpreter must not make the tool try to exec ""."""
        monkeypatch.setattr(sys, "executable", "")
        assert CodeExecutorTool()._interpreter() == "python3"


# ── Fix 6: dead URLs are remembered and not re-fetched ───────────────────────


class TestNormalizeURL:
    """One page, one key — whatever the entity typed."""

    @pytest.mark.parametrize("raw,expected", [
        ("https://example.com/a", "https://example.com/a"),
        ("https://example.com/a/", "https://example.com/a"),
        ("https://EXAMPLE.com/a", "https://example.com/a"),
        ("HTTPS://Example.COM/a", "https://example.com/a"),
        ("https://example.com/a#intro", "https://example.com/a"),
        ("example.com/a", "https://example.com/a"),
        ("  https://example.com/a  ", "https://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("http://example.com:80/a", "http://example.com/a"),
        ("https://example.com", "https://example.com"),
        ("https://example.com/", "https://example.com"),
    ])
    def test_variants_collapse(self, raw: str, expected: str) -> None:
        assert normalize_url(raw) == expected

    def test_the_query_string_is_part_of_the_page(self) -> None:
        assert normalize_url("https://x.test/s?q=a") != normalize_url("https://x.test/s?q=b")
        assert normalize_url("https://x.test/s?q=a") == "https://x.test/s?q=a"

    def test_the_scheme_is_part_of_the_page(self) -> None:
        assert normalize_url("http://x.test/a") != normalize_url("https://x.test/a")

    def test_a_nondefault_port_is_kept(self) -> None:
        assert normalize_url("https://x.test:8443/a") == "https://x.test:8443/a"

    def test_empty_input_has_no_key(self) -> None:
        assert normalize_url("") == ""
        assert normalize_url("   ") == ""

    def test_unparseable_input_still_produces_a_key(self) -> None:
        assert normalize_url("https://x.test:notaport/a")

    @pytest.mark.asyncio
    async def test_a_failed_fetch_reports_its_key(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def forbidden(*args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(
                403, request=httpx.Request("GET", "https://x.test/a/"),
            )

        monkeypatch.setattr(httpx.AsyncClient, "get", forbidden)
        result = await WebFetchTool().execute(url="https://x.test/a/")

        assert not result.success
        assert result.metadata["url_key"] == "https://x.test/a"
        assert result.metadata["failure"] == "http_status"
        assert result.metadata["status_code"] == 403


class TestDeadURLsAreNotRefetched:
    """Phase A's done-when: a 403'd URL is not re-fetched inside the window."""

    @pytest.mark.asyncio
    async def test_a_403_is_remembered_under_its_url(self, tmp_path: Path) -> None:
        loop = build_loop(tmp_path, name="remember")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop._failed_commands
        key, error, _tick = loop._failed_commands[-1]
        assert key == "https://example.com/a"
        assert "403" in error

    @pytest.mark.asyncio
    async def test_the_url_is_not_fetched_again(self, tmp_path: Path) -> None:
        tool = RecordingFetchTool()
        loop = build_loop(tmp_path, name="noretry", tools=[tool])

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        assert len(tool.calls) == 1

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert len(tool.calls) == 1  # the second fetch never left the box
        assert loop._last_decision is not None
        assert loop._last_decision.action_type == ActionType.TOOL_USE

    @pytest.mark.asyncio
    async def test_a_real_403_is_not_refetched_in_a_mocked_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The phase's done-when, through the real tool and a real 403.

        Two think-ticks, both deciding to fetch the same page: the first
        request leaves and comes back 403, the second never opens a socket.
        """
        requested: list[str] = []

        async def forbidden(_self: Any, url: str, **kwargs: Any) -> httpx.Response:
            requested.append(url)
            return httpx.Response(403, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx.AsyncClient, "get", forbidden)
        loop = build_loop(tmp_path, name="real403", tools=[WebFetchTool()])

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        assert requested == ["https://example.com/a"]
        assert "403" in (loop._last_action_result or "")

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert requested == ["https://example.com/a"]  # no second request
        assert "was NOT attempted" in (loop._last_action_result or "")

    @pytest.mark.asyncio
    async def test_the_entity_is_told_why(self, tmp_path: Path) -> None:
        """Suppression without feedback is the defect, not the fix."""
        loop = build_loop(tmp_path, name="told")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        result = loop._last_action_result or ""
        assert "was NOT attempted" in result
        assert "https://example.com/a" in result
        assert "403" in result
        assert "DIFFERENT URL" in result

    @pytest.mark.asyncio
    async def test_url_variants_are_blocked_too(self, tmp_path: Path) -> None:
        """A trailing slash must not buy a fresh attempt at a dead page."""
        tool = RecordingFetchTool()
        loop = build_loop(tmp_path, name="variants", tools=[tool])
        loop._failed_commands.append(
            ("https://example.com/a", "HTTP 403 error", 1),
        )
        loop._tick_number = 2

        for variant in (
            "https://example.com/a/",
            "HTTPS://Example.com/a",
            "example.com/a",
            "https://example.com/a#section",
        ):
            decision = Decision(
                action_type=ActionType.TOOL_USE,
                tool_name="web_fetch",
                tool_args={"url": variant},
                reasoning="read it",
            )
            assert await loop._act(decision)
        assert tool.calls == []

    @pytest.mark.asyncio
    async def test_a_different_url_still_fetches(self, tmp_path: Path) -> None:
        tool = RecordingFetchTool(error=None)
        loop = build_loop(tmp_path, name="different", tools=[tool])
        loop._failed_commands.append(("https://example.com/a", "HTTP 403 error", 1))
        loop._tick_number = 2

        await loop._act(Decision(
            action_type=ActionType.TOOL_USE,
            tool_name="web_fetch",
            tool_args={"url": "https://example.com/b"},
            reasoning="read the other one",
        ))
        assert tool.calls == [{"url": "https://example.com/b"}]

    @pytest.mark.asyncio
    async def test_the_block_expires(self, tmp_path: Path) -> None:
        tool = RecordingFetchTool(error=None)
        config = PrometheusConfig()
        config.search.fetch_block_ticks = 10
        loop = build_loop(tmp_path, name="expire", tools=[tool], config=config)
        loop._failed_commands.append(("https://example.com/a", "HTTP 403 error", 1))

        loop._tick_number = 10  # 9 ticks later: still inside the window
        await loop._act(Decision(
            action_type=ActionType.TOOL_USE, tool_name="web_fetch",
            tool_args={"url": "https://example.com/a"}, reasoning="read it",
        ))
        assert tool.calls == []

        loop._tick_number = 11  # the window has passed
        await loop._act(Decision(
            action_type=ActionType.TOOL_USE, tool_name="web_fetch",
            tool_args={"url": "https://example.com/a"}, reasoning="read it",
        ))
        assert tool.calls == [{"url": "https://example.com/a"}]

    @pytest.mark.asyncio
    async def test_suppression_does_not_extend_the_block(self, tmp_path: Path) -> None:
        """Re-recording the failure on every attempt would make it permanent."""
        tool = RecordingFetchTool(error=None)
        config = PrometheusConfig()
        config.search.fetch_block_ticks = 5
        loop = build_loop(tmp_path, name="norefresh", tools=[tool], config=config)
        loop._failed_commands.append(("https://example.com/a", "HTTP 403 error", 1))

        blocked = Decision(
            action_type=ActionType.TOOL_USE, tool_name="web_fetch",
            tool_args={"url": "https://example.com/a"}, reasoning="read it",
        )
        for tick in (2, 3, 4, 5):
            loop._tick_number = tick
            await loop._act(blocked)

        assert len(loop._failed_commands) == 1
        assert loop._failed_commands[0][2] == 1  # still the original tick

        loop._tick_number = 6
        await loop._act(blocked)
        assert tool.calls == [{"url": "https://example.com/a"}]

    @pytest.mark.asyncio
    async def test_zero_ticks_disables_the_block(self, tmp_path: Path) -> None:
        tool = RecordingFetchTool()
        config = PrometheusConfig()
        config.search.fetch_block_ticks = 0
        loop = build_loop(tmp_path, name="disabled", tools=[tool], config=config)

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert len(tool.calls) == 2
        assert loop._failed_commands  # failures are still remembered

    @pytest.mark.asyncio
    async def test_the_dead_url_reaches_the_perception_warning(
        self, tmp_path: Path,
    ) -> None:
        """The decision warnings are half of "steer away" — same memory."""
        loop = build_loop(tmp_path, name="warned")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        perception = await loop._perceive(1.0)
        assert "https://example.com/a" in perception.summary
        assert "FAILED" in perception.summary

    @pytest.mark.asyncio
    async def test_the_suppression_is_an_event(self, tmp_path: Path) -> None:
        import json

        log = tmp_path / "events-evt.jsonl"
        loop = build_loop(tmp_path, name="evt")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        await loop._event_logger.close()

        events = [
            json.loads(line) for line in log.read_text().splitlines() if line.strip()
        ]
        suppressions = [e for e in events if e["event_type"] == "tool.fetch_suppressed"]
        assert len(suppressions) == 1
        data = suppressions[0]["data"]
        assert data["tool"] == "web_fetch"
        assert data["reason"] == "url_recently_failed"
        assert data["url_key"] == "https://example.com/a"
        assert data["suppressed_args"] == {"url": "https://example.com/a"}
        assert data["ticks_remaining"] > 0
        assert "403" in data["remembered_error"]

        # The tick that made the decision is still recorded as a failed
        # web_fetch, so a run full of suppressions does not read as calmer
        # than it was. The suppression event is what separates "the page
        # 403'd" from "the loop refused to ask again".
        suppressed_tick = [
            e for e in events
            if e["event_type"] == "consciousness.tick"
            and e["data"]["tick_number"] == 2
        ]
        assert len(suppressed_tick) == 1
        tick_data = suppressed_tick[0]["data"]
        assert tick_data["action"] == "tool_use"
        assert tick_data["tool_name"] == "web_fetch"
        assert tick_data["tool_success"] is False

    @pytest.mark.asyncio
    async def test_a_suppressed_fetch_spends_no_rate_limit_budget(
        self, tmp_path: Path,
    ) -> None:
        """Nothing left the box, so nothing was spent on the world."""
        loop = build_loop(tmp_path, name="budget")
        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()
        spent = loop.rate_limiter.count()

        loop._drives.get_drive("curiosity").set_value(0.95)
        await loop.tick()

        assert loop.rate_limiter.count() == spent

    @pytest.mark.asyncio
    async def test_the_circuit_breaker_will_not_force_a_blocked_url(
        self, tmp_path: Path,
    ) -> None:
        """A forced action is still an action — the breaker gets no exemption."""
        from prometheus.core.goals import Goal, NextAction

        tool = RecordingFetchTool()
        loop = build_loop(
            tmp_path, name="breaker", tools=[tool, NamedTool("journal")],
        )
        goal = Goal(
            title="Read the tide archive",
            description="Find and read a tide table archive.",
            next_actions=[NextAction(
                description="Read the archive page",
                tool="web_fetch",
                tool_args={"url": "https://example.com/a"},
            )],
        )
        loop._goals._active_goal = goal

        available = loop._tools.list()
        assert loop._select_forced_action(available)[0]["name"] == "web_fetch"

        loop._failed_commands.append(("https://example.com/a", "HTTP 403 error", 1))
        loop._tick_number = 2
        forced = loop._select_forced_action(available)

        assert forced is not None
        assert forced[0]["name"] != "web_fetch"

    def test_analyze_counts_suppressions(self) -> None:
        """A suppression is a run statistic, not a grep."""
        analysis = analyze_events([
            {
                "event_type": "tool.fetch_suppressed",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "data": {
                    "tool": "web_fetch", "reason": "url_recently_failed",
                    "url_key": "https://example.com/a",
                },
            },
            {
                "event_type": "tool.fetch_suppressed",
                "timestamp": "2026-01-01T00:01:00+00:00",
                "data": {
                    "tool": "web_fetch", "reason": "url_recently_failed",
                    "url_key": "https://example.com/a",
                },
            },
        ])

        assert analysis.tools.fetch_suppressed == 2
        assert analysis.tools.fetch_suppressed_by_url == {"https://example.com/a": 2}
        # The event itself contributes to neither counter: no tool ran and no
        # socket opened. The *tick* that made the decision is still recorded
        # as a failed web_fetch (see the test below), so a run that keeps
        # reaching for dead pages does not read as calmer than it was.
        assert analysis.tools.total_uses == 0
        assert analysis.tools.net_requests == 0

    def test_a_suppressed_tick_still_counts_as_a_failed_attempt(self) -> None:
        """The entity tried and it did not work — the tick says so."""
        analysis = analyze_events([
            {
                "event_type": "consciousness.tick",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "data": {
                    "tick_number": 2, "parse_path": "structured",
                    "action": "tool_use", "tool_name": "web_fetch",
                    "tool_success": False,
                },
            },
            {
                "event_type": "tool.fetch_suppressed",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "data": {"tool": "web_fetch", "url_key": "https://example.com/a"},
            },
        ])

        assert analysis.tools.total_uses == 1
        assert analysis.tools.failures == 1
        assert analysis.tools.unknown_outcome == 0
        assert analysis.tools.fetch_suppressed == 1

    def test_old_logs_have_no_suppressions_and_still_analyze(self) -> None:
        analysis = analyze_events([
            {
                "event_type": "consciousness.tick",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "data": {"tick_number": 1, "parse_path": "structured"},
            },
        ])
        assert analysis.tools.fetch_suppressed == 0
        assert analysis.decisions.total == 1
