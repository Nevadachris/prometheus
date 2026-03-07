"""Web search tool — allows the entity to search the internet.

Satisfies curiosity and novelty drives by enabling information discovery.
Uses the duckduckgo-search library for real search results.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class WebSearchTool(BaseTool):
    """Search the internet for information.

    Uses the duckduckgo-search library for real DDG search results
    with titles, snippets, and URLs.
    """

    def __init__(self, timeout: float = 15.0, max_results: int = 5) -> None:
        self._timeout = timeout
        self._max_results = max_results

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
            results = await asyncio.wait_for(
                self._search(query),
                timeout=self._timeout,
            )
            return results
        except asyncio.TimeoutError:
            return ToolResult(success=False, error=f"Search timed out for query: {query}")
        except Exception as e:
            logger.warning(f"DDG search failed, trying fallback: {e}")
            return await self._fallback_search(query)

    async def _search(self, query: str) -> ToolResult:
        """Perform search using duckduckgo-search library."""
        loop = asyncio.get_event_loop()

        def _do_search() -> list[dict[str, str]]:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=self._max_results))

        raw_results = await loop.run_in_executor(None, _do_search)

        if not raw_results:
            return ToolResult(
                success=True,
                output=f"No results found for '{query}'. Try different search terms.",
                metadata={"query": query, "count": 0},
            )

        formatted = []
        for r in raw_results:
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            formatted.append(f"**{title}**\n{body}\nURL: {href}")

        output = f"Search results for '{query}':\n\n" + "\n\n---\n\n".join(formatted)

        return ToolResult(
            success=True,
            output=output,
            metadata={
                "query": query,
                "count": len(raw_results),
                "source": "duckduckgo",
            },
        )

    async def _fallback_search(self, query: str) -> ToolResult:
        """Fallback to DuckDuckGo Instant Answer API if main search fails."""
        try:
            import httpx
            async with httpx.AsyncClient(timeout=self._timeout) as client:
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
                        metadata={"query": query, "source": "duckduckgo_instant"},
                    )

            return ToolResult(
                success=True,
                output=f"No results found for '{query}'. Try more specific terms.",
                metadata={"query": query},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Search failed: {str(e)}")
