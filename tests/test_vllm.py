"""Tests for the vLLM provider — Phase 3.

Covers the phase's "done when" criteria:
- the provider is unit-tested against a mock server (an in-process
  OpenAI-compatible endpoint backing a real httpx client, so headers, URLs and
  request bodies are asserted as the server would see them);
- the structured-output fallback path (guided_json -> json_object + schema in
  prompt) is exercised in both directions;
- the consciousness loop boots end-to-end with primary=vllm against that
  mocked endpoint;
- containment: every request the provider makes goes to the ONE configured
  base URL.
"""

import ast
import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from prometheus.api.server import PrometheusApp
from prometheus.config import LLMConfig, PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm import create_provider
from prometheus.llm.base import LLMProvider, Message, MessageRole
from prometheus.llm.vllm import VLLMProvider, normalize_base_url
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.semantic import SemanticMemory
from prometheus.tools.base import BaseTool, ToolResult
from prometheus.tools.registry import ToolRegistry

BASE_URL = "http://inference.test:8000/v1"

GOAL_PAYLOAD: dict[str, Any] = {
    "title": "Map the drive dynamics",
    "description": "Study how the drive system behaves over long runs.",
    "open_questions": ["Which drive dominates after an hour?"],
    "next_actions": [
        {"description": "Search for drive-dynamics writeups", "tool": "web_search"},
    ],
    "drives_served": {"curiosity": 0.8},
}

DECISION_PAYLOAD: dict[str, Any] = {"action_type": "wait", "reasoning": "observing"}

MONOLOGUE = "I keep circling back to how my drives move over a long run."


# ── Mock vLLM server ─────────────────────────────────────────────────────────


def _default_responder(body: dict[str, Any] | None) -> str:
    """Answer like a served model: JSON when JSON was asked for, prose otherwise."""
    body = body or {}
    schema = body.get("guided_json")
    if schema is None and body.get("response_format"):
        # json_object fallback: the schema is restated in the last message.
        last = (body.get("messages") or [{}])[-1].get("content", "")
        schema = {"properties": {"title": {}}} if '"title"' in last else {}
    if schema is None:
        return MONOLOGUE
    return json.dumps(GOAL_PAYLOAD if "title" in (schema.get("properties") or {})
                      else DECISION_PAYLOAD)


class MockVLLMServer:
    """In-process OpenAI-compatible endpoint for the provider's httpx client.

    Scriptable: `statuses` replays HTTP status codes before serving normally,
    `raises` replays transport exceptions, `reject_guided_json` emulates a build
    without a guided-decoding backend.
    """

    def __init__(
        self,
        *,
        responder: Callable[[dict[str, Any] | None], str] = _default_responder,
        models: list[str] | None = None,
        reject_guided_json: bool = False,
        statuses: list[int] | None = None,
        raises: list[Exception | None] | None = None,
    ) -> None:
        self.responder = responder
        self.models = models if models is not None else ["test-model"]
        self.reject_guided_json = reject_guided_json
        self.statuses = list(statuses or [])
        self.raises = list(raises or [])
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any] | None] = []

    @property
    def chat_bodies(self) -> list[dict[str, Any]]:
        return [
            body for request, body in zip(self.requests, self.bodies)
            if request.url.path.endswith("/chat/completions") and body is not None
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append(request)
        self.bodies.append(body)

        if self.raises:
            exc = self.raises.pop(0)
            if exc is not None:
                raise exc
        if self.statuses:
            status = self.statuses.pop(0)
            if status != 200:
                return httpx.Response(status, json={"error": "scripted failure"})

        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"id": name, "object": "model"} for name in self.models],
            })

        if self.reject_guided_json and body is not None and "guided_json" in body:
            return httpx.Response(400, json={
                "error": {"message": "unknown field: guided_json", "type": "BadRequest"},
            })

        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": (body or {}).get("model", "test-model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": self.responder(body)},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        })


def make_provider(server: MockVLLMServer, **overrides: Any) -> VLLMProvider:
    """A VLLMProvider whose transport is the in-process mock server."""
    config = LLMConfig(**{
        "provider": "vllm",
        "model": "test-model",
        "base_url": BASE_URL,
        "api_key": "test-key",
        **overrides,
    })
    provider = VLLMProvider(config)
    provider.client = httpx.AsyncClient(
        transport=httpx.MockTransport(server.handler),
        headers=dict(provider.client.headers),
        timeout=config.timeout,
    )
    return provider


def user(text: str) -> list[Message]:
    return [Message(role=MessageRole.USER, content=text)]


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action_type": {"type": "string"},
        "reasoning": {"type": "string"},
    },
    "required": ["action_type"],
}


# ── Base URL ─────────────────────────────────────────────────────────────────


class TestBaseUrlNormalization:
    """The configured URL is normalized to the API root — never invented."""

    @pytest.mark.parametrize("raw,expected", [
        ("http://host:8000", "http://host:8000/v1"),
        ("http://host:8000/", "http://host:8000/v1"),
        ("http://host:8000/v1", "http://host:8000/v1"),
        ("http://host:8000/v1/", "http://host:8000/v1"),
        ("http://host:8000/openai/v1", "http://host:8000/openai/v1"),
        ("  http://host:8000  ", "http://host:8000/v1"),
    ])
    def test_normalizes(self, raw: str, expected: str) -> None:
        assert normalize_base_url(raw) == expected

    def test_unset_base_url_falls_back_to_localhost(self) -> None:
        assert normalize_base_url(None) == "http://localhost:8000/v1"
        assert normalize_base_url("") == "http://localhost:8000/v1"

    def test_provider_uses_normalized_url(self) -> None:
        provider = VLLMProvider(LLMConfig(provider="vllm", base_url="http://host:9000"))
        assert provider.base_url == "http://host:9000/v1"


# ── Generation ───────────────────────────────────────────────────────────────


class TestVLLMGenerate:
    @pytest.mark.asyncio
    async def test_generate_maps_response(self) -> None:
        server = MockVLLMServer(responder=lambda body: "Hello from vLLM!")
        provider = make_provider(server)

        result = await provider.generate(user("Hi"))

        assert result.content == "Hello from vLLM!"
        assert result.model == "test-model"
        assert result.usage == {"input_tokens": 11, "output_tokens": 7}

    @pytest.mark.asyncio
    async def test_posts_to_chat_completions_on_configured_host(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        await provider.generate(user("Hi"))

        assert str(server.requests[0].url) == f"{BASE_URL}/chat/completions"
        assert server.requests[0].method == "POST"

    @pytest.mark.asyncio
    async def test_sends_api_key_as_bearer_header(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, api_key="secret-key")

        await provider.generate(user("Hi"))

        assert server.requests[0].headers["authorization"] == "Bearer secret-key"

    @pytest.mark.asyncio
    async def test_no_auth_header_without_api_key(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, api_key="")

        await provider.generate(user("Hi"))

        assert "authorization" not in server.requests[0].headers

    @pytest.mark.asyncio
    async def test_payload_uses_config_defaults(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, temperature=0.55, max_tokens=321)

        await provider.generate(user("Hi"))

        body = server.chat_bodies[0]
        assert body["model"] == "test-model"
        assert body["temperature"] == 0.55
        assert body["max_tokens"] == 321
        assert body["stream"] is False
        assert body["messages"] == [{"role": "user", "content": "Hi"}]

    @pytest.mark.asyncio
    async def test_per_call_overrides_win(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, temperature=0.8, max_tokens=4096)

        await provider.generate(user("Hi"), temperature=0.1, max_tokens=16)

        body = server.chat_bodies[0]
        assert body["temperature"] == 0.1
        assert body["max_tokens"] == 16

    @pytest.mark.asyncio
    async def test_extra_params_ride_along_but_never_clobber_core_fields(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, extra_params={
            "top_p": 0.9, "top_k": 40, "model": "hijacked", "temperature": 9.9,
        })

        await provider.generate(user("Hi"))

        body = server.chat_bodies[0]
        assert body["top_p"] == 0.9
        assert body["top_k"] == 40
        assert body["model"] == "test-model"
        assert body["temperature"] == 0.8

    @pytest.mark.asyncio
    async def test_all_message_roles_are_sent(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        await provider.generate([
            Message(role=MessageRole.SYSTEM, content="You are Prometheus."),
            Message(role=MessageRole.USER, content="Hi"),
            Message(role=MessageRole.ASSISTANT, content="Hello"),
        ])

        assert [m["role"] for m in server.chat_bodies[0]["messages"]] == [
            "system", "user", "assistant",
        ]

    @pytest.mark.asyncio
    async def test_recovers_native_tool_calls(self) -> None:
        """Empty content + tool_calls must not read as "the entity said nothing"."""
        server = MockVLLMServer()
        server.handler = lambda request: httpx.Response(200, json={  # type: ignore[assignment]
            "model": "test-model",
            "choices": [{"message": {
                "content": "", "tool_calls": [{"function": {"name": "shell"}}],
            }}],
        })
        provider = make_provider(server)

        result = await provider.generate(user("Hi"))
        assert "tool_calls" in result.content

    @pytest.mark.asyncio
    async def test_recovers_reasoning_content(self) -> None:
        server = MockVLLMServer()
        server.handler = lambda request: httpx.Response(200, json={  # type: ignore[assignment]
            "model": "test-model",
            "choices": [{"message": {"content": None, "reasoning_content": "thinking..."}}],
        })
        provider = make_provider(server)

        result = await provider.generate(user("Hi"))
        assert result.content == "thinking..."

    @pytest.mark.asyncio
    async def test_empty_choices_yields_empty_content(self) -> None:
        server = MockVLLMServer()
        server.handler = lambda request: httpx.Response(  # type: ignore[assignment]
            200, json={"model": "test-model", "choices": []},
        )
        provider = make_provider(server)

        result = await provider.generate(user("Hi"))
        assert result.content == ""


# ── Retry semantics (copied from the Ollama provider) ────────────────────────


class TestVLLMRetry:
    @pytest.mark.asyncio
    async def test_retries_5xx_then_succeeds(self) -> None:
        server = MockVLLMServer(statuses=[503, 500])
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            result = await provider.generate(user("Hi"))

        assert result.content == MONOLOGUE
        assert len(server.requests) == 3

    @pytest.mark.asyncio
    async def test_retries_connect_error_then_succeeds(self) -> None:
        server = MockVLLMServer(raises=[httpx.ConnectError("connection refused")])
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            result = await provider.generate(user("Hi"))

        assert result.content == MONOLOGUE
        assert len(server.requests) == 2

    @pytest.mark.asyncio
    async def test_exhausted_retries_raise_last_error(self) -> None:
        server = MockVLLMServer(statuses=[500, 500, 500, 500])
        provider = make_provider(server)

        with (patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()),
              pytest.raises(httpx.HTTPStatusError)):
            await provider.generate(user("Hi"))

        assert len(server.requests) == 4  # first attempt + 3 retries

    @pytest.mark.asyncio
    async def test_read_timeout_is_never_retried(self) -> None:
        """A slow generation is legitimate — retrying doubles load on a busy GPU."""
        server = MockVLLMServer(raises=[httpx.ReadTimeout("generation is slow")])
        provider = make_provider(server)

        with (patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()),
              pytest.raises(httpx.ReadTimeout)):
            await provider.generate(user("Hi"))

        assert len(server.requests) == 1

    @pytest.mark.asyncio
    async def test_4xx_is_never_retried(self) -> None:
        server = MockVLLMServer(statuses=[401])
        provider = make_provider(server)

        with (patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()),
              pytest.raises(httpx.HTTPStatusError)):
            await provider.generate(user("Hi"))

        assert len(server.requests) == 1

    @pytest.mark.asyncio
    async def test_retry_backoff_uses_ollama_delays(self) -> None:
        server = MockVLLMServer(statuses=[500, 500, 500, 500])
        provider = make_provider(server)
        sleeper = AsyncMock()

        with (patch("prometheus.llm.vllm.asyncio.sleep", new=sleeper),
              pytest.raises(httpx.HTTPStatusError)):
            await provider.generate(user("Hi"))

        assert [call.args[0] for call in sleeper.call_args_list] == [2, 5, 10]


# ── Structured output: two-tier defense ──────────────────────────────────────


class TestVLLMStructured:
    @pytest.mark.asyncio
    async def test_guided_json_is_the_primary_path(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        result = await provider.generate_structured(user("Decide"), SCHEMA)

        assert result == DECISION_PAYLOAD
        assert server.chat_bodies[0]["guided_json"] == SCHEMA
        assert provider.last_structured_path == "guided_json"
        assert len(server.requests) == 1

    @pytest.mark.asyncio
    async def test_decision_temperature_override_is_passed(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        await provider.generate_structured(user("Decide"), SCHEMA, temperature=0.2)

        assert server.chat_bodies[0]["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_falls_back_to_json_object_when_guided_json_rejected(self) -> None:
        server = MockVLLMServer(reject_guided_json=True)
        provider = make_provider(server)

        result = await provider.generate_structured(user("Decide"), SCHEMA)

        assert result == DECISION_PAYLOAD
        assert provider.last_structured_path == "json_object_fallback"
        fallback = server.chat_bodies[1]
        assert "guided_json" not in fallback
        assert fallback["response_format"] == {"type": "json_object"}
        # The schema is restated in the prompt, since nothing constrains decoding.
        assert "action_type" in fallback["messages"][-1]["content"]
        assert fallback["messages"][0]["content"] == "Decide"

    @pytest.mark.asyncio
    async def test_guided_json_rejection_latches_off_for_the_run(self) -> None:
        """A server without guided decoding must not cost a round trip per decision."""
        server = MockVLLMServer(reject_guided_json=True)
        provider = make_provider(server)

        await provider.generate_structured(user("Decide"), SCHEMA)
        assert len(server.requests) == 2

        await provider.generate_structured(user("Decide again"), SCHEMA)
        assert len(server.requests) == 3  # straight to the fallback
        assert "guided_json" not in server.chat_bodies[-1]

    @pytest.mark.asyncio
    async def test_falls_back_when_guided_output_is_unparseable(self) -> None:
        """A 5xx-free but malformed reply still gets the second tier."""
        replies = ["not json at all", json.dumps(DECISION_PAYLOAD)]
        server = MockVLLMServer(responder=lambda body: replies.pop(0))
        provider = make_provider(server)

        result = await provider.generate_structured(user("Decide"), SCHEMA)

        assert result == DECISION_PAYLOAD
        assert provider.last_structured_path == "json_object_fallback"
        assert len(server.requests) == 2

    @pytest.mark.asyncio
    async def test_parse_failure_does_not_latch_guided_json_off(self) -> None:
        """One bad generation is not evidence the server lacks guided decoding."""
        replies = ["not json", json.dumps(DECISION_PAYLOAD), json.dumps(DECISION_PAYLOAD)]
        server = MockVLLMServer(responder=lambda body: replies.pop(0))
        provider = make_provider(server)

        await provider.generate_structured(user("Decide"), SCHEMA)
        await provider.generate_structured(user("Decide again"), SCHEMA)

        assert provider.last_structured_path == "guided_json"
        assert "guided_json" in server.chat_bodies[-1]

    @pytest.mark.asyncio
    async def test_strips_markdown_fences(self) -> None:
        fenced = "```json\n" + json.dumps(DECISION_PAYLOAD) + "\n```"
        server = MockVLLMServer(responder=lambda body: fenced)
        provider = make_provider(server)

        assert await provider.generate_structured(user("Decide"), SCHEMA) == DECISION_PAYLOAD

    @pytest.mark.asyncio
    async def test_both_tiers_failing_raises_for_the_decision_engine(self) -> None:
        """The decision engine's freeform path is the next defense — let it see this."""
        server = MockVLLMServer(responder=lambda body: "still not json")
        provider = make_provider(server)

        with pytest.raises(json.JSONDecodeError):
            await provider.generate_structured(user("Decide"), SCHEMA)

        assert len(server.requests) == 2

    @pytest.mark.asyncio
    async def test_every_call_emits_a_greppable_info_line(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The provider's observability treatment: one line per call, with path."""
        server = MockVLLMServer(reject_guided_json=True)
        provider = make_provider(server)

        with caplog.at_level("INFO", logger="prometheus.llm.vllm"):
            await provider.generate(user("Hi"))
            await provider.generate_structured(user("Decide"), SCHEMA)

        lines = [record.getMessage() for record in caplog.records]
        assert any("[vllm:primary] text ok path=freeform" in line for line in lines)
        assert any("[vllm:primary] structured ok path=json_object_fallback" in line
                   for line in lines)
        assert any("in=11 out=7" in line for line in lines)

    @pytest.mark.asyncio
    async def test_structured_retries_5xx_like_generate(self) -> None:
        server = MockVLLMServer(statuses=[503])
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            result = await provider.generate_structured(user("Decide"), SCHEMA)

        assert result == DECISION_PAYLOAD
        assert provider.last_structured_path == "guided_json"


# ── Startup checks ───────────────────────────────────────────────────────────


class TestVLLMHealthAndPrewarm:
    @pytest.mark.asyncio
    async def test_health_check_hits_only_the_configured_models_url(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        result = await provider.health_check()

        assert str(server.requests[0].url) == f"{BASE_URL}/models"
        assert server.requests[0].method == "GET"
        assert result["ok"] is True
        assert result["model_available"] is True
        assert result["models"] == ["test-model"]
        assert result["endpoint"] == "primary"

    @pytest.mark.asyncio
    async def test_health_check_flags_a_model_the_server_does_not_serve(self) -> None:
        server = MockVLLMServer(models=["some-other-model"])
        provider = make_provider(server)

        result = await provider.health_check()

        assert result["ok"] is True
        assert result["model_available"] is False

    @pytest.mark.asyncio
    async def test_health_check_never_raises_when_endpoint_is_down(self) -> None:
        server = MockVLLMServer(raises=[httpx.ConnectError("refused")] * 4)
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            result = await provider.health_check()

        assert result["ok"] is False
        assert "ConnectError" in result["error"]
        assert result["latency_ms"] >= 0

    @pytest.mark.asyncio
    async def test_prewarm_issues_one_token_generation(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)

        assert await provider.prewarm() is True
        assert server.chat_bodies[0]["max_tokens"] == 1

    @pytest.mark.asyncio
    async def test_prewarm_failure_is_not_fatal(self) -> None:
        server = MockVLLMServer(raises=[httpx.ConnectError("refused")] * 4)
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            assert await provider.prewarm() is False

    @pytest.mark.asyncio
    async def test_role_labels_the_endpoint(self) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, role="background")

        assert provider.role == "background"
        assert (await provider.health_check())["endpoint"] == "background"

    @pytest.mark.asyncio
    async def test_close_closes_the_client(self) -> None:
        provider = make_provider(MockVLLMServer())
        await provider.close()
        assert provider.client.is_closed


# ── Containment ──────────────────────────────────────────────────────────────


class TestContainment:
    @pytest.mark.asyncio
    async def test_every_request_targets_the_single_configured_endpoint(self) -> None:
        """The two configured base URLs are the entity's only remote reach."""
        server = MockVLLMServer(reject_guided_json=True)
        provider = make_provider(server)

        await provider.health_check()
        await provider.generate(user("Hi"))
        await provider.generate_structured(user("Decide"), SCHEMA)
        await provider.prewarm()

        assert server.requests
        for request in server.requests:
            assert str(request.url).startswith(BASE_URL), request.url

    def test_no_url_beyond_config_is_hardcoded(self) -> None:
        """Only the localhost default may appear as a URL literal in the module.

        Guards the containment rule at the source level: any future endpoint
        that is not the configured one would have to be written down here.
        """
        source = (Path(__file__).resolve().parents[1]
                  / "prometheus" / "llm" / "vllm.py").read_text()
        tree = ast.parse(source)
        docstrings = {
            ast.get_docstring(node, clean=False)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef))
        }
        urls = {
            url
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value not in docstrings
            for url in re.findall(r"https?://\S+", node.value)
        }
        assert urls <= {"http://localhost:8000/v1"}, urls


# ── Factory ──────────────────────────────────────────────────────────────────


class TestFactory:
    def test_creates_vllm_provider(self) -> None:
        provider = create_provider(LLMConfig(provider="vllm", base_url=BASE_URL))
        assert isinstance(provider, VLLMProvider)
        assert isinstance(provider, LLMProvider)

    def test_resolved_endpoint_configures_the_provider(self) -> None:
        config = LLMConfig(
            provider="vllm",
            api_key="shared-key",
            background={"base_url": "http://gpu1.test:8001/v1", "model": "dreamer"},
            primary={"base_url": "http://gpu0.test:8000/v1", "model": "thinker"},
        )
        foreground = create_provider(config.resolve_primary())
        background = create_provider(config.resolve_background())

        assert foreground.base_url == "http://gpu0.test:8000/v1"
        assert foreground.config.model == "thinker"
        assert foreground.role == "primary"
        assert background.base_url == "http://gpu1.test:8001/v1"
        assert background.config.model == "dreamer"
        assert background.role == "background"
        assert background.config.api_key == "shared-key"


# ── Startup wiring ───────────────────────────────────────────────────────────


class TestServerStartupWiring:
    def test_app_resolves_both_endpoints(self) -> None:
        config = PrometheusConfig()
        config.llm = LLMConfig(
            provider="vllm",
            primary={"base_url": "http://gpu0.test:8000/v1", "model": "thinker"},
            background={"base_url": "http://gpu1.test:8001/v1", "model": "dreamer"},
        )
        app = PrometheusApp(config)

        assert app.primary_llm_config.model == "thinker"
        assert app.primary_llm_config.role == "primary"
        assert app.background_llm_config.model == "dreamer"
        assert app.background_llm_config.role == "background"

    @pytest.mark.asyncio
    async def test_health_check_logs_a_jsonl_event(self, tmp_path: Path) -> None:
        app = PrometheusApp(PrometheusConfig())
        app.event_logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        provider = make_provider(MockVLLMServer())

        await app._health_check_llm(provider, provider.config)
        await app.event_logger.close()

        events = [json.loads(line) for line in
                  (tmp_path / "events.jsonl").read_text().splitlines() if line.strip()]
        health = [e for e in events if e["event_type"] == "llm.health"]
        assert len(health) == 1
        assert health[0]["outcome"] == "ok"
        assert health[0]["data"]["base_url"] == BASE_URL
        assert health[0]["data"]["provider"] == "vllm"

    @pytest.mark.asyncio
    async def test_dead_endpoint_is_logged_not_fatal(self, tmp_path: Path) -> None:
        app = PrometheusApp(PrometheusConfig())
        app.event_logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        server = MockVLLMServer(raises=[httpx.ConnectError("refused")] * 4)
        provider = make_provider(server)

        with patch("prometheus.llm.vllm.asyncio.sleep", new=AsyncMock()):
            await app._health_check_llm(provider, provider.config)
        await app.event_logger.close()

        events = [json.loads(line) for line in
                  (tmp_path / "events.jsonl").read_text().splitlines() if line.strip()]
        health = next(e for e in events if e["event_type"] == "llm.health")
        assert health["outcome"] == "failed"

    @pytest.mark.asyncio
    async def test_prewarm_event_is_logged(self, tmp_path: Path) -> None:
        app = PrometheusApp(PrometheusConfig())
        app.event_logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        provider = make_provider(MockVLLMServer())

        await app._prewarm_llm(provider, provider.config)
        await app.event_logger.close()

        events = [json.loads(line) for line in
                  (tmp_path / "events.jsonl").read_text().splitlines() if line.strip()]
        prewarm = [e for e in events if e["event_type"] == "llm.prewarm"]
        assert prewarm and prewarm[0]["outcome"] == "ok"
        assert prewarm[0]["data"]["endpoint"] == "primary"

    @pytest.mark.asyncio
    async def test_providers_without_health_check_are_skipped(self, tmp_path: Path) -> None:
        """Ollama and the cloud providers have no endpoint check — that's fine."""
        app = PrometheusApp(PrometheusConfig())
        app.event_logger = EventLogger(log_path=str(tmp_path / "events.jsonl"))
        ollama = create_provider(LLMConfig(provider="ollama"))

        await app._health_check_llm(ollama, LLMConfig(provider="ollama"))
        await app.event_logger.close()
        await ollama.close()

        text = (tmp_path / "events.jsonl").read_text() if (tmp_path / "events.jsonl").exists() else ""
        assert "llm.health" not in text


# ── End-to-end: the loop runs on vLLM ────────────────────────────────────────


class VLLMTestTool(BaseTool):
    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Mock search tool"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "novelty"]

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="Search result: drive dynamics writeup")


def build_vllm_loop(tmp_path: Path, provider: VLLMProvider, name: str = "e2e") -> ConsciousnessLoop:
    config = PrometheusConfig()
    config.llm = provider.config
    config.persistence.path = str(tmp_path / "self_state.json")
    config.goals.db_path = str(tmp_path / "goals.db")
    config.memory.episodic_db_path = str(tmp_path / f"chroma-{name}")
    # The loop interpolates its cadence between min and max tick rate, so both
    # must be small for a lifecycle test to see more than one tick.
    config.consciousness.base_tick_rate = 0.05
    config.consciousness.min_tick_rate = 0.01
    config.consciousness.max_tick_rate = 0.05

    registry = ToolRegistry()
    registry.register(VLLMTestTool())

    return ConsciousnessLoop(
        config=config,
        llm=provider,
        event_bus=EventBus(namespace=f"test-vllm-{name}"),
        event_logger=EventLogger(log_path=str(tmp_path / f"events-{name}.jsonl")),
        episodic_memory=EpisodicMemory(
            db_path=str(tmp_path / f"chroma-{name}"), collection_name=f"vllm_{name}",
        ),
        semantic_memory=SemanticMemory(db_path=str(tmp_path / f"semantic-{name}.db")),
        tool_registry=registry,
    )


class TestLoopBootsOnVLLM:
    @pytest.mark.asyncio
    async def test_tick_thinks_and_decides_through_the_endpoint(self, tmp_path: Path) -> None:
        server = MockVLLMServer()
        provider = make_provider(server, decision_temperature=0.2)
        loop = build_vllm_loop(tmp_path, provider)
        loop._drives.get_drive("novelty").set_value(0.9)

        await loop.tick()
        await loop.tick()

        assert loop._current_thought is not None
        assert MONOLOGUE in loop._current_thought.content
        # The decision came from constrained decoding, not the freeform fallback.
        assert loop._last_decision is not None
        assert loop._last_decision.parse_path == "structured"
        assert provider.last_structured_path == "guided_json"
        # The goal layer's spawn call went through the same endpoint.
        assert loop.goal_system.active_goal is not None
        assert loop.goal_system.active_goal.title == GOAL_PAYLOAD["title"]
        # Decision temperature reached the wire.
        decisions = [b for b in server.chat_bodies if "action_type" in str(b.get("guided_json"))]
        assert decisions and decisions[0]["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_loop_starts_and_stops_against_the_mocked_endpoint(
        self, tmp_path: Path,
    ) -> None:
        server = MockVLLMServer()
        provider = make_provider(server)
        loop = build_vllm_loop(tmp_path, provider, name="lifecycle")
        loop._drives.get_drive("novelty").set_value(0.9)

        await loop.start()
        for _ in range(100):  # generous budget; exits as soon as two ticks land
            await asyncio.sleep(0.1)
            if loop._tick_number >= 2:
                break
        await loop.stop()

        assert loop._tick_number >= 2
        assert server.requests
        assert not loop.is_running

    @pytest.mark.asyncio
    async def test_app_startup_boots_the_whole_stack_on_vllm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`prometheus start` with primary=vllm, against the mocked endpoint."""
        monkeypatch.chdir(tmp_path)  # keep data/ and logs/ inside the tmp dir
        server = MockVLLMServer()
        created: list[VLLMProvider] = []

        def fake_create_provider(cfg: LLMConfig) -> VLLMProvider:
            provider = VLLMProvider(cfg)
            provider.client = httpx.AsyncClient(
                transport=httpx.MockTransport(server.handler),
                headers=dict(provider.client.headers),
                timeout=cfg.timeout,
            )
            created.append(provider)
            return provider

        config = PrometheusConfig()
        config.llm = LLMConfig(
            provider="vllm",
            api_key="test-key",
            prewarm=True,
            decision_temperature=0.2,
            primary={"base_url": BASE_URL, "model": "test-model"},
            background={"base_url": "http://inference.test:8001/v1", "model": "dreamer"},
        )
        config.drives.novelty.initial_value = 0.9  # so the first tick thinks
        config.consciousness.max_tick_rate = 0.05
        config.consciousness.min_tick_rate = 0.01

        app = PrometheusApp(config)
        monkeypatch.setattr("prometheus.api.server.create_provider", fake_create_provider)

        await app._startup()
        try:
            assert app.consciousness is not None
            for _ in range(100):
                await asyncio.sleep(0.1)
                if app.consciousness._last_decision is not None:
                    break
            assert app.consciousness.is_running
        finally:
            await app._shutdown()

        # Two providers were opened, one per configured endpoint: the
        # foreground mind on `primary`, the background mind on `background`.
        # (Phase 3 resolved the background endpoint without opening it; the
        # background mind now owns that handle's lifecycle.)
        assert len(created) == 2
        by_role = {p.role: p for p in created}
        assert set(by_role) == {"primary", "background"}
        foreground = by_role["primary"]
        background = by_role["background"]
        assert foreground.base_url == BASE_URL
        assert background.base_url == "http://inference.test:8001/v1"
        assert background.config.model == "dreamer"
        # …and shutdown released both connections to the inference host.
        assert foreground.client.is_closed
        assert background.client.is_closed
        # It thought and decided over the wire, through constrained decoding.
        assert app.consciousness._last_decision is not None
        assert app.consciousness._last_decision.parse_path == "structured"
        assert foreground.last_structured_path == "guided_json"
        # Startup checks ran against the configured endpoint and were logged.
        # Logs rotate per boot, so the file is `logs/events-<boot stamp>.jsonl`
        # — one per run rather than one for all of them (Build Plan 2 Phase F).
        assert str(server.requests[0].url) == f"{BASE_URL}/models"
        boot_logs = sorted((tmp_path / "logs").glob("events*.jsonl"))
        assert boot_logs == [Path(app.event_logger.path).resolve()]
        events = [json.loads(line) for line in
                  boot_logs[0].read_text().splitlines() if line.strip()]
        types = {e["event_type"] for e in events}
        assert {"llm.health", "llm.prewarm"} <= types

    @pytest.mark.asyncio
    async def test_no_background_block_shares_one_provider(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With no `llm.background`, both minds share one provider object.

        Opening a second client against the same endpoint would double the
        connections for no benefit, and closing a shared provider twice at
        shutdown would be a double-close.
        """
        monkeypatch.chdir(tmp_path)
        server = MockVLLMServer()
        created: list[VLLMProvider] = []
        closes: list[VLLMProvider] = []

        def fake_create_provider(cfg: LLMConfig) -> VLLMProvider:
            provider = VLLMProvider(cfg)
            provider.client = httpx.AsyncClient(
                transport=httpx.MockTransport(server.handler),
                headers=dict(provider.client.headers),
                timeout=cfg.timeout,
            )
            original_close = provider.close

            async def counting_close() -> None:
                closes.append(provider)
                await original_close()

            provider.close = counting_close  # type: ignore[method-assign]
            created.append(provider)
            return provider

        config = PrometheusConfig()
        config.llm = LLMConfig(
            provider="vllm",
            api_key="test-key",
            primary={"base_url": BASE_URL, "model": "test-model"},
        )
        config.consciousness.max_tick_rate = 0.05
        config.consciousness.min_tick_rate = 0.01

        app = PrometheusApp(config)
        monkeypatch.setattr("prometheus.api.server.create_provider", fake_create_provider)

        await app._startup()
        shared_foreground = app.llm
        shared_background = app.background_llm
        await app._shutdown()

        # One endpoint configured -> one client, handed to both minds.
        assert len(created) == 1
        assert shared_foreground is shared_background
        assert config.llm.has_distinct_background() is False
        # The background endpoint still resolves — it just resolves to the primary's.
        assert app.background_llm_config.base_url == BASE_URL
        assert app.background_llm_config.model == "test-model"
        # Closed exactly once, not once per mind.
        assert closes == [created[0]]
        assert created[0].client.is_closed

    @pytest.mark.asyncio
    async def test_loop_survives_a_json_object_only_endpoint(self, tmp_path: Path) -> None:
        """No guided-decoding backend still yields structured decisions."""
        server = MockVLLMServer(reject_guided_json=True)
        provider = make_provider(server)
        loop = build_vllm_loop(tmp_path, provider, name="fallback")
        loop._drives.get_drive("novelty").set_value(0.9)

        await loop.tick()
        await loop.tick()

        assert loop._last_decision is not None
        assert loop._last_decision.parse_path == "structured"
        assert provider.last_structured_path == "json_object_fallback"
