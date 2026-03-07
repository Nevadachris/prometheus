"""Ollama (local) LLM provider."""

import json
from typing import Any

import httpx

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole


class OllamaProvider(LLMProvider):
    """LLM provider for locally-running Ollama models."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_url = (config.base_url or "http://localhost:11434").rstrip("/")
        self.client = httpx.AsyncClient(timeout=config.timeout)

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using a local Ollama model."""
        formatted_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": formatted_messages,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else self.config.temperature,
            },
        }
        if max_tokens is not None or self.config.max_tokens:
            payload["options"]["num_predict"] = (
                max_tokens if max_tokens is not None else self.config.max_tokens
            )

        url = f"{self.base_url}/api/chat"
        response = await self.client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

        return LLMResponse(
            content=data["message"]["content"],
            model=data.get("model", self.config.model),
            usage={
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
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
        """Generate a structured JSON response using Ollama."""
        augmented_messages = list(messages)
        augmented_messages.append(Message(
            role=MessageRole.USER,
            content=(
                f"Respond with valid JSON matching this schema:\n"
                f"```json\n{json.dumps(schema, indent=2)}\n```\n"
                f"Output ONLY the JSON, no other text."
            ),
        ))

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
