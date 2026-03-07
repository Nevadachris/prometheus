"""OpenAI LLM provider."""

import json
from typing import Any

import httpx

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole


class OpenAIProvider(LLMProvider):
    """LLM provider for the OpenAI API."""

    API_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
        )

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using the OpenAI API."""
        formatted_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": formatted_messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }

        response = await self.client.post(self.API_URL, json=payload)
        response.raise_for_status()
        data = response.json()

        choice = data["choices"][0]
        return LLMResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.config.model),
            usage={
                "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
            },
            raw=data,
        )

    async def generate_structured(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a structured JSON response using OpenAI."""
        formatted_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]
        formatted_messages.append({
            "role": "user",
            "content": (
                f"Respond with valid JSON matching this schema:\n"
                f"```json\n{json.dumps(schema, indent=2)}\n```\n"
                f"Output ONLY the JSON, no other text."
            ),
        })

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": formatted_messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
            "response_format": {"type": "json_object"},
        }

        response = await self.client.post(self.API_URL, json=payload)
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"]
        return json.loads(content)

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
