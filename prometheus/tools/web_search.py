"""Web search tool — allows the entity to search the internet.

Satisfies curiosity and novelty drives by enabling information discovery.
"""

from __future__ import annotations

from typing import Any

import httpx

from prometheus.tools.base import BaseTool, ToolResult


class WebSearchTool(BaseTool):
    """Search the internet for information.

    Uses a configurable search endpoint. Falls back to a simple
    HTTP fetch if no search API is configured.
    """

    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the internet for information on any topic"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "novelty"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                },
            },
            "required": ["query"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a web search.

        Args:
            query: The search query string.

        Returns:
            ToolResult with search results or error.
        """
        query = kwargs.get("query", "")
        if not query:
            return ToolResult(success=False, error="No search query provided")

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                # Use DuckDuckGo Instant Answer API (no API key needed)
                response = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": "1"},
                )
                response.raise_for_status()
                data = response.json()

                results = []
                if data.get("AbstractText"):
                    results.append(f"Summary: {data['AbstractText']}")
                    if data.get("AbstractSource"):
                        results.append(f"Source: {data['AbstractSource']}")

                for topic in data.get("RelatedTopics", [])[:5]:
                    if isinstance(topic, dict) and "Text" in topic:
                        results.append(f"- {topic['Text']}")

                if results:
                    return ToolResult(
                        success=True,
                        output="\n".join(results),
                        metadata={"query": query, "source": "duckduckgo"},
                    )
                else:
                    return ToolResult(
                        success=True,
                        output=f"No detailed results found for '{query}'. The topic may require more specific search terms.",
                        metadata={"query": query},
                    )

        except httpx.TimeoutException:
            return ToolResult(success=False, error=f"Search timed out for query: {query}")
        except Exception as e:
            return ToolResult(success=False, error=f"Search failed: {str(e)}")
