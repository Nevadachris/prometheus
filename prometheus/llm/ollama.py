"""Ollama (local) LLM provider."""

import asyncio
import json
import logging
from typing import Any

import httpx

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole

logger = logging.getLogger(__name__)

# Retry delays (seconds) for transient connection / 5xx errors. A local model
# can briefly refuse connections or 500 while it is loading/swapping; these are
# safe to retry. Read timeouts are NOT retried (a slow generation is legitimate).
_RETRY_DELAYS = [2, 5, 10]


class OllamaProvider(LLMProvider):
    """LLM provider for locally-running Ollama models.

    Hardened for local 30B-class models: it sets an explicit context window,
    keeps the model resident, retries transient connection failures, and uses
    Ollama's grammar-constrained structured-output mode for decisions so that
    JSON parsing does not silently fail and leave the entity passive.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_url = (config.base_url or "http://localhost:11434").rstrip("/")
        self.client = httpx.AsyncClient(timeout=config.timeout)

    def _build_options(
        self, temperature: float | None, max_tokens: int | None,
    ) -> dict[str, Any]:
        """Build the Ollama `options` block from config + per-call overrides."""
        options: dict[str, Any] = {
            "temperature": temperature if temperature is not None else self.config.temperature,
        }
        if max_tokens is not None or self.config.max_tokens:
            options["num_predict"] = (
                max_tokens if max_tokens is not None else self.config.max_tokens
            )
        if self.config.num_ctx:
            options["num_ctx"] = self.config.num_ctx
        return options

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: Any | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using a local Ollama model.

        Args:
            response_format: When provided, sent as Ollama's ``format`` field.
                Pass ``"json"`` for valid-JSON mode, or a JSON Schema dict for
                grammar-constrained decoding.
        """
        formatted_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": formatted_messages,
            "stream": False,
            "options": self._build_options(temperature, max_tokens),
        }
        if self.config.keep_alive:
            payload["keep_alive"] = self.config.keep_alive
        if response_format is not None:
            payload["format"] = response_format

        data = await self._post_with_retry(payload)

        message = data.get("message") or {}
        content = message.get("content", "")
        # Some models surface native tool calls in a separate field rather than
        # the text content; serialize them so downstream parsing can recover them.
        if not content and message.get("tool_calls"):
            content = json.dumps({"tool_calls": message["tool_calls"]})

        return LLMResponse(
            content=content,
            model=data.get("model", self.config.model),
            usage={
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
            },
            raw=data,
        )

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to /api/chat, retrying transient connection errors and 5xx."""
        url = f"{self.base_url}/api/chat"
        last_exc: Exception | None = None
        for attempt, delay in enumerate([0] + _RETRY_DELAYS):  # first attempt: no delay
            if delay:
                logger.warning(
                    "Ollama request failed (%s), retrying in %ds (attempt %d/%d)",
                    last_exc, delay, attempt, len(_RETRY_DELAYS),
                )
                await asyncio.sleep(delay)
            try:
                response = await self.client.post(url, json=payload)
                if response.status_code >= 500:
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    continue
                response.raise_for_status()
                return response.json()
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                last_exc = e
                continue
        # All retries exhausted
        raise last_exc  # type: ignore[misc]

    async def generate_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a structured JSON response using Ollama.

        Primary path uses grammar-constrained decoding (``format=<schema>``),
        which guarantees syntactically valid JSON matching the schema — this is
        the main defense against parse failures silently degrading decisions.
        Older Ollama builds that reject a schema ``format`` fall back to
        ``format="json"`` plus an explicit schema instruction in the prompt.
        """
        try:
            response = await self.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=schema,
            )
            return self._parse_json(response.content)
        except (json.JSONDecodeError, httpx.HTTPStatusError) as exc:
            logger.warning(
                "Ollama schema-constrained decode failed (%s); "
                "retrying with format=json + prompt instruction", exc,
            )
            augmented = list(messages)
            augmented.append(Message(
                role=MessageRole.USER,
                content=(
                    f"Respond with valid JSON matching this schema:\n"
                    f"```json\n{json.dumps(schema, indent=2)}\n```\n"
                    f"Output ONLY the JSON, no other text."
                ),
            ))
            response = await self.generate(
                augmented,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format="json",
            )
            return self._parse_json(response.content)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Strip markdown fences and parse JSON (safety net for non-constrained output)."""
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return json.loads(text.strip())

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
