"""Anthropic (Claude) LLM provider."""

import asyncio
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Retry delays in seconds for transient API errors (429, 529)
_RETRY_DELAYS = [2, 5, 10]

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole


class AnthropicProvider(LLMProvider):
    """LLM provider for Anthropic's Claude API."""

    API_URL = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout,
            headers={
                "x-api-key": config.api_key,
                "anthropic-version": self.API_VERSION,
                "content-type": "application/json",
            },
        )

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using Claude."""
        system_message = None
        chat_messages = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_message = msg.content
            else:
                chat_messages.append({"role": msg.role.value, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": chat_messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }
        if system_message:
            payload["system"] = system_message

        data = await self._post_with_retry(payload)

        content = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                content += block["text"]

        return LLMResponse(
            content=content,
            model=data.get("model", self.config.model),
            usage={
                "input_tokens": data.get("usage", {}).get("input_tokens", 0),
                "output_tokens": data.get("usage", {}).get("output_tokens", 0),
            },
            raw=data,
        )

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to the API with retry on transient errors (429, 529)."""
        last_exc: Exception | None = None
        for attempt, delay in enumerate(
            [0] + _RETRY_DELAYS,  # First attempt has no delay
        ):
            if delay:
                logger.warning(
                    "Anthropic API returned %s, retrying in %ds (attempt %d/%d)",
                    last_exc, delay, attempt, len(_RETRY_DELAYS),
                )
                await asyncio.sleep(delay)
            try:
                response = await self.client.post(self.API_URL, json=payload)
                if response.status_code in (429, 529):
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    continue
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (429, 529):
                    last_exc = e
                    continue
                raise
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
        """Generate a structured JSON response using Claude."""
        schema_instruction = (
            f"Respond with valid JSON matching this schema:\n"
            f"```json\n{json.dumps(schema, indent=2)}\n```\n"
            f"Output ONLY the JSON, no other text."
        )

        augmented_messages = list(messages)
        augmented_messages.append(Message(role=MessageRole.USER, content=schema_instruction))

        response = await self.generate(
            augmented_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

        text = response.content.strip()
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
