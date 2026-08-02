"""Tests for LLM provider interface and factory."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from prometheus.config import LLMConfig
from prometheus.llm import create_provider


def _mock_response(status_code: int, json_data: dict) -> httpx.Response:
    """Create a mock httpx Response with a request attached."""
    request = httpx.Request("POST", "https://test.example.com")
    return httpx.Response(status_code, json=json_data, request=request)
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole
from prometheus.llm.anthropic import AnthropicProvider
from prometheus.llm.openai import OpenAIProvider
from prometheus.llm.openrouter import OpenRouterProvider
from prometheus.llm.ollama import OllamaProvider
from prometheus.llm.vllm import VLLMProvider


class TestMessage:
    """Tests for the Message model."""

    def test_create_system_message(self) -> None:
        msg = Message(role=MessageRole.SYSTEM, content="You are helpful.")
        assert msg.role == MessageRole.SYSTEM
        assert msg.content == "You are helpful."

    def test_create_user_message(self) -> None:
        msg = Message(role=MessageRole.USER, content="Hello")
        assert msg.role == MessageRole.USER

    def test_create_assistant_message(self) -> None:
        msg = Message(role=MessageRole.ASSISTANT, content="Hi there")
        assert msg.role == MessageRole.ASSISTANT


class TestLLMResponse:
    """Tests for the LLMResponse model."""

    def test_create_response(self) -> None:
        resp = LLMResponse(
            content="Hello!",
            model="test-model",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        assert resp.content == "Hello!"
        assert resp.model == "test-model"
        assert resp.usage["input_tokens"] == 10

    def test_response_defaults(self) -> None:
        resp = LLMResponse(content="Hi", model="test")
        assert resp.usage == {}
        assert resp.raw == {}


class TestProviderFactory:
    """Tests for the create_provider factory function."""

    def test_create_anthropic_provider(self) -> None:
        config = LLMConfig(provider="anthropic", api_key="test-key")
        provider = create_provider(config)
        assert isinstance(provider, AnthropicProvider)

    def test_create_openai_provider(self) -> None:
        config = LLMConfig(provider="openai", api_key="test-key")
        provider = create_provider(config)
        assert isinstance(provider, OpenAIProvider)

    def test_create_openrouter_provider(self) -> None:
        config = LLMConfig(provider="openrouter", api_key="test-key")
        provider = create_provider(config)
        assert isinstance(provider, OpenRouterProvider)

    def test_create_ollama_provider(self) -> None:
        config = LLMConfig(provider="ollama")
        provider = create_provider(config)
        assert isinstance(provider, OllamaProvider)

    def test_create_vllm_provider(self) -> None:
        config = LLMConfig(provider="vllm", base_url="http://inference.test:8000/v1")
        provider = create_provider(config)
        assert isinstance(provider, VLLMProvider)

    def test_unknown_provider_raises(self) -> None:
        config = LLMConfig(provider="unknown")
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_provider(config)

    def test_all_providers_are_llm_provider(self) -> None:
        providers = [
            ("anthropic", LLMConfig(provider="anthropic", api_key="k")),
            ("openai", LLMConfig(provider="openai", api_key="k")),
            ("openrouter", LLMConfig(provider="openrouter", api_key="k")),
            ("ollama", LLMConfig(provider="ollama")),
            ("vllm", LLMConfig(provider="vllm")),
        ]
        for name, config in providers:
            provider = create_provider(config)
            assert isinstance(provider, LLMProvider), f"{name} is not an LLMProvider"


class TestAnthropicProvider:
    """Tests for the Anthropic provider with mocked HTTP."""

    @pytest.fixture
    def provider(self) -> AnthropicProvider:
        config = LLMConfig(provider="anthropic", api_key="test-key", model="claude-test")
        return AnthropicProvider(config)

    @pytest.mark.asyncio
    async def test_generate(self, provider: AnthropicProvider) -> None:
        mock_response = _mock_response(
            200,{
                "content": [{"type": "text", "text": "Hello from Claude!"}],
                "model": "claude-test",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=mock_response)

        messages = [
            Message(role=MessageRole.SYSTEM, content="You are helpful."),
            Message(role=MessageRole.USER, content="Hi"),
        ]
        result = await provider.generate(messages)

        assert result.content == "Hello from Claude!"
        assert result.model == "claude-test"
        assert result.usage["input_tokens"] == 10

    @pytest.mark.asyncio
    async def test_generate_separates_system_message(self, provider: AnthropicProvider) -> None:
        mock_response = _mock_response(
            200,{
                "content": [{"type": "text", "text": "Response"}],
                "model": "claude-test",
                "usage": {},
            },
        )
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=mock_response)

        messages = [
            Message(role=MessageRole.SYSTEM, content="System prompt"),
            Message(role=MessageRole.USER, content="User message"),
        ]
        await provider.generate(messages)

        call_args = provider.client.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["system"] == "System prompt"
        assert len(payload["messages"]) == 1
        assert payload["messages"][0]["role"] == "user"

    @pytest.mark.asyncio
    async def test_close(self, provider: AnthropicProvider) -> None:
        provider.client = AsyncMock()
        provider.client.aclose = AsyncMock()
        await provider.close()
        provider.client.aclose.assert_called_once()


class TestOpenAIProvider:
    """Tests for the OpenAI provider with mocked HTTP."""

    @pytest.fixture
    def provider(self) -> OpenAIProvider:
        config = LLMConfig(provider="openai", api_key="test-key", model="gpt-test")
        return OpenAIProvider(config)

    @pytest.mark.asyncio
    async def test_generate(self, provider: OpenAIProvider) -> None:
        mock_response = _mock_response(
            200,{
                "choices": [{"message": {"content": "Hello from GPT!"}}],
                "model": "gpt-test",
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            },
        )
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=mock_response)

        messages = [Message(role=MessageRole.USER, content="Hi")]
        result = await provider.generate(messages)

        assert result.content == "Hello from GPT!"
        assert result.usage["input_tokens"] == 8


class TestOllamaProvider:
    """Tests for the Ollama provider with mocked HTTP."""

    @pytest.fixture
    def provider(self) -> OllamaProvider:
        config = LLMConfig(provider="ollama", model="llama-test")
        return OllamaProvider(config)

    @pytest.mark.asyncio
    async def test_generate(self, provider: OllamaProvider) -> None:
        mock_response = _mock_response(
            200,{
                "message": {"content": "Hello from Llama!"},
                "model": "llama-test",
                "prompt_eval_count": 12,
                "eval_count": 6,
            },
        )
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=mock_response)

        messages = [Message(role=MessageRole.USER, content="Hi")]
        result = await provider.generate(messages)

        assert result.content == "Hello from Llama!"
        assert result.usage["input_tokens"] == 12

    @pytest.mark.asyncio
    async def test_uses_correct_url(self, provider: OllamaProvider) -> None:
        mock_response = _mock_response(
            200,{
                "message": {"content": "Response"},
                "model": "llama-test",
            },
        )
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=mock_response)

        messages = [Message(role=MessageRole.USER, content="Hi")]
        await provider.generate(messages)

        call_args = provider.client.post.call_args
        url = call_args[0][0] if call_args[0] else call_args.kwargs.get("url", "")
        assert "api/chat" in str(url)

    def test_custom_base_url(self) -> None:
        config = LLMConfig(provider="ollama", model="test", base_url="http://myhost:1234")
        provider = OllamaProvider(config)
        assert provider.base_url == "http://myhost:1234"

    @pytest.mark.asyncio
    async def test_generate_includes_num_ctx_and_keep_alive(self) -> None:
        config = LLMConfig(
            provider="ollama", model="llama-test", num_ctx=32768, keep_alive="30m",
        )
        provider = OllamaProvider(config)
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=_mock_response(
            200, {"message": {"content": "ok"}, "model": "llama-test"},
        ))

        await provider.generate([Message(role=MessageRole.USER, content="Hi")])

        payload = provider.client.post.call_args.kwargs["json"]
        assert payload["options"]["num_ctx"] == 32768
        assert payload["keep_alive"] == "30m"

    @pytest.mark.asyncio
    async def test_generate_structured_uses_schema_format(
        self, provider: OllamaProvider,
    ) -> None:
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=_mock_response(
            200, {"message": {"content": '{"action_type": "wait", "reasoning": "ok"}'},
                  "model": "llama-test"},
        ))

        schema = {"type": "object", "properties": {"action_type": {"type": "string"}}}
        result = await provider.generate_structured([Message(role=MessageRole.USER, content="Hi")], schema)

        # Grammar-constrained decoding: the JSON schema is passed as `format`.
        payload = provider.client.post.call_args.kwargs["json"]
        assert payload["format"] == schema
        assert result["action_type"] == "wait"

    @pytest.mark.asyncio
    async def test_post_retries_on_5xx_then_succeeds(self, provider: OllamaProvider) -> None:
        ok = _mock_response(200, {"message": {"content": "recovered"}, "model": "llama-test"})
        err = _mock_response(503, {"error": "loading model"})
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(side_effect=[err, ok])

        # Patch sleep so the retry backoff doesn't actually wait.
        with patch("prometheus.llm.ollama.asyncio.sleep", new=AsyncMock()):
            result = await provider.generate([Message(role=MessageRole.USER, content="Hi")])

        assert result.content == "recovered"
        assert provider.client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_generate_recovers_native_tool_calls(self, provider: OllamaProvider) -> None:
        # Some models return tool calls in a separate field with empty content.
        provider.client = AsyncMock()
        provider.client.post = AsyncMock(return_value=_mock_response(
            200, {"message": {"content": "", "tool_calls": [{"function": {"name": "shell"}}]},
                  "model": "llama-test"},
        ))

        result = await provider.generate([Message(role=MessageRole.USER, content="Hi")])
        assert "tool_calls" in result.content
