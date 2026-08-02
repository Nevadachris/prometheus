"""LLM provider abstraction layer."""

import importlib

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole


def create_provider(config: LLMConfig) -> LLMProvider:
    """Factory function to create an LLM provider from config.

    Args:
        config: A resolved *endpoint* configuration — `config.llm.resolve_primary()`
            or `.resolve_background()`, not the raw `llm` block when it carries
            per-endpoint `primary`/`background` sub-blocks.

    Returns:
        Configured LLMProvider instance.

    Raises:
        ValueError: If the provider type is not supported.
    """
    provider_map = {
        "anthropic": "prometheus.llm.anthropic:AnthropicProvider",
        "openai": "prometheus.llm.openai:OpenAIProvider",
        "openrouter": "prometheus.llm.openrouter:OpenRouterProvider",
        "ollama": "prometheus.llm.ollama:OllamaProvider",
        "vllm": "prometheus.llm.vllm:VLLMProvider",
    }

    if config.provider not in provider_map:
        raise ValueError(
            f"Unknown LLM provider: '{config.provider}'. "
            f"Supported: {', '.join(provider_map.keys())}"
        )

    module_path, class_name = provider_map[config.provider].rsplit(":", 1)
    module = importlib.import_module(module_path)
    provider_class = getattr(module, class_name)
    return provider_class(config)


__all__ = ["LLMProvider", "LLMResponse", "Message", "MessageRole", "create_provider"]
