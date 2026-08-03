"""Web search tool — allows the entity to search the internet.

Satisfies curiosity and novelty drives by enabling information discovery.
Supports multiple search providers: Brave Search API (primary), the `ddgs`
library (fallback), and DuckDuckGo Instant Answer API (last resort).

All three providers answer to one contract: results, or an honest failure that
names what to change. See `no_results` and `FETCH_NEXT_HINT`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from prometheus.tools.audit import NetRequestSink, audit_net_request
from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
DDG_INSTANT_ANSWER_URL = "https://api.duckduckgo.com/"
DDG_LIBRARY_URL = "https://duckduckgo.com/"
"""The `ddgs` library makes its own requests, so this is the host it is known
to call rather than a URL this module builds. It is audited as an
intent-to-request: the alternative is a silent egress path."""

FETCH_NEXT_HINT = (
    "NEXT STEP: these are titles and snippets only. To actually learn "
    "something, use web_fetch on one of the URLs above and read it. "
    "Do not run this same search again."
)
"""Appended to every formatted result set. A search returns titles and
snippets, which read like knowledge and are not — the entity searched 37 times
without a single fetch before this line existed. It names the next tool by
name because that is the step it was failing to take."""

DDG_LIBRARY_PACKAGE = "ddgs"
"""The import name of the DuckDuckGo client library. `duckduckgo_search` was
renamed to `ddgs` upstream; the declared dependency in `pyproject.toml` must
name the same package this module imports, or the library provider raises
ImportError on every search and the tool silently degrades to the instant-
answer API. `tests/test_field_fixes.py` pins the two together."""


def no_results(query: str, source: str) -> ToolResult:
    """The empty-search contract, defined once for every provider.

    An empty result set is a FAILURE, not a success with sad prose. Returning
    `success=True` there was measured doing real damage: the entity read "no
    results found" as an accomplished search, curiosity was satisfied by the
    non-answer, and it repeated the same query for dozens of ticks. The error
    text tells it the one thing it can act on — change the query.
    """
    return ToolResult(
        success=False,
        error=(
            f"No results found for '{query}'. Try DIFFERENT search terms — "
            f"repeating this query will fail again."
        ),
        output="",
        metadata={"query": query, "count": 0, "source": source},
    )


class WebSearchTool(BaseTool):
    """Search the internet for information.

    Uses Brave Search API as the primary provider when an API key is
    configured, with fallback to DuckDuckGo.
    """

    def __init__(
        self,
        brave_api_key: str = "",
        max_results: int = 5,
        country: str = "us",
        search_lang: str = "en",
        timeout: float = 15.0,
        event_logger: NetRequestSink | None = None,
    ) -> None:
        self._brave_api_key = brave_api_key
        self._max_results = max_results
        self._country = country
        self._search_lang = search_lang
        self._timeout = timeout
        # Outbound audit sink: each provider attempt emits `net_request` before
        # it leaves, so a search that falls through all three providers leaves
        # three entries rather than one (docs/OPERATIONS.md).
        self._event_logger = event_logger

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the internet for information on any topic. "
            "Use SHORT queries (2-6 words) for best results."
        )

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
                    "description": (
                        "Short search query (2-6 words). "
                        "Example: 'AI consciousness research 2025'"
                    ),
                },
            },
            "required": ["query"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute a web search using the best available provider.

        Tries providers in order: Brave → DuckDuckGo library → DDG Instant Answer API.
        """
        query = kwargs.get("query", "")
        if not query:
            return ToolResult(success=False, error="No search query provided")

        # Try Brave Search API first (if configured)
        if self._brave_api_key:
            try:
                result = await asyncio.wait_for(
                    self._brave_search(query), timeout=self._timeout,
                )
                return result
            except asyncio.TimeoutError:
                logger.warning("Brave search timed out, falling back to DDG")
            except Exception as e:
                logger.warning(f"Brave search failed: {e}, falling back to DDG")

        # Try duckduckgo-search library
        try:
            result = await asyncio.wait_for(
                self._ddg_search(query), timeout=self._timeout,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("DDG search timed out, trying instant answer API")
        except Exception as e:
            logger.warning(f"DDG search failed: {e}, trying instant answer API")

        # Last resort: DuckDuckGo Instant Answer API
        return await self._ddg_instant_answer(query)

    async def _brave_search(self, query: str) -> ToolResult:
        """Search using Brave Search API."""
        await audit_net_request(
            self._event_logger, tool=self.name, url=BRAVE_SEARCH_URL,
            method="GET", provider="brave",
        )
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(
                BRAVE_SEARCH_URL,
                params={
                    "q": query,
                    "count": self._max_results,
                    "country": self._country,
                    "search_lang": self._search_lang,
                },
                headers={
                    "X-Subscription-Token": self._brave_api_key,
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        results = []
        for item in data.get("web", {}).get("results", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "description": item.get("description", ""),
            })

        if not results:
            return no_results(query, "brave")

        formatted = self._format_results(query, results)
        logger.info(f"Brave search for '{query}': {len(results)} results")

        return ToolResult(
            success=True,
            output=formatted,
            metadata={"query": query, "count": len(results), "source": "brave"},
        )

    async def _ddg_search(self, query: str) -> ToolResult:
        """Search using duckduckgo-search library."""
        await audit_net_request(
            self._event_logger, tool=self.name, url=DDG_LIBRARY_URL,
            method="GET", provider="duckduckgo_library",
        )
        loop = asyncio.get_event_loop()

        def _do_search() -> list[dict[str, str]]:
            from ddgs import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=self._max_results))

        raw_results = await loop.run_in_executor(None, _do_search)

        if not raw_results:
            return no_results(query, "duckduckgo")

        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "description": r.get("body", ""),
            }
            for r in raw_results
        ]

        formatted = self._format_results(query, results)
        logger.info(f"DDG search for '{query}': {len(results)} results")

        return ToolResult(
            success=True,
            output=formatted,
            metadata={"query": query, "count": len(results), "source": "duckduckgo"},
        )

    async def _ddg_instant_answer(self, query: str) -> ToolResult:
        """Fallback to DuckDuckGo Instant Answer API."""
        await audit_net_request(
            self._event_logger, tool=self.name, url=DDG_INSTANT_ANSWER_URL,
            method="GET", provider="duckduckgo_instant",
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.get(
                    DDG_INSTANT_ANSWER_URL,
                    params={"q": query, "format": "json", "no_html": "1"},
                )
                response.raise_for_status()
                data = response.json()

                parts = []
                if data.get("AbstractText"):
                    parts.append(f"Summary: {data['AbstractText']}")
                    if data.get("AbstractSource"):
                        parts.append(f"Source: {data['AbstractSource']}")

                for topic in data.get("RelatedTopics", [])[:5]:
                    if isinstance(topic, dict) and "Text" in topic:
                        parts.append(f"- {topic['Text']}")

                if parts:
                    logger.info(f"DDG instant answer for '{query}'")
                    return ToolResult(
                        success=True,
                        output="\n".join(parts),
                        metadata={"query": query, "source": "duckduckgo_instant"},
                    )

            # The last-resort provider answers to the same contract as the
            # other two: nothing found is a failure the entity can act on.
            return no_results(query, "duckduckgo_instant")
        except Exception as e:
            return ToolResult(success=False, error=f"All search providers failed: {str(e)}")

    @staticmethod
    def _format_results(query: str, results: list[dict[str, str]]) -> str:
        """Format search results into readable text."""
        lines = [f"Search results for '{query}':\n"]
        for i, r in enumerate(results, 1):
            title = r.get("title", "Untitled")
            url = r.get("url", "")
            desc = r.get("description", "No description available.")
            lines.append(f"{i}. **{title}**")
            if url:
                lines.append(f"   {url}")
            lines.append(f"   {desc}")
            lines.append("")
        lines.append(FETCH_NEXT_HINT)
        return "\n".join(lines)
