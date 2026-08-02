"""Web page fetching tool — read the content of any web page.

Allows the entity to follow up on search results by reading full articles,
documentation, and web pages. Satisfies curiosity through genuine discovery.
"""

from __future__ import annotations

import html.parser
import logging
import re
from typing import Any

import httpx

from prometheus.tools.audit import NetRequestSink, audit_net_request
from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# Browser-like User-Agent to avoid being blocked
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Tags whose content should be removed entirely (not just the tags)
_STRIP_CONTENT_TAGS = {
    "script", "style", "noscript", "svg", "head", "nav", "footer", "header",
}


class _HTMLTextExtractor(html.parser.HTMLParser):
    """Simple HTML-to-text converter using stdlib html.parser."""

    def __init__(self) -> None:
        super().__init__()
        self._text_parts: list[str] = []
        self._skip_stack: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in _STRIP_CONTENT_TAGS:
            self._skip_stack += 1
        elif tag.lower() in ("br", "hr"):
            self._text_parts.append("\n")
        elif tag.lower() in ("p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr"):
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _STRIP_CONTENT_TAGS:
            self._skip_stack = max(0, self._skip_stack - 1)

    def handle_data(self, data: str) -> None:
        if self._skip_stack == 0:
            self._text_parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._text_parts)
        # Collapse whitespace runs into single spaces, preserve newlines
        lines = raw.splitlines()
        cleaned = []
        for line in lines:
            stripped = re.sub(r"[ \t]+", " ", line).strip()
            if stripped:
                cleaned.append(stripped)
        return "\n".join(cleaned)


def _html_to_text(html_content: str) -> str:
    """Extract readable text from HTML content."""
    extractor = _HTMLTextExtractor()
    try:
        extractor.feed(html_content)
    except Exception:
        pass
    return extractor.get_text()


class WebFetchTool(BaseTool):
    """Fetch and read the content of a web page.

    Returns the text content of the page, stripped of HTML tags.
    Useful for reading articles, documentation, and pages found via search.
    """

    def __init__(
        self,
        max_chars: int = 4000,
        timeout: float = 15.0,
        max_redirects: int = 3,
        event_logger: NetRequestSink | None = None,
    ) -> None:
        self._max_chars = max_chars
        self._timeout = timeout
        self._max_redirects = max_redirects
        # Outbound audit sink: every fetch emits `net_request` with the full
        # URL before the connection opens (docs/OPERATIONS.md).
        self._event_logger = event_logger

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return (
            "Fetch and read the text content of a web page given its URL. "
            "Use this to read articles, documentation, or pages found via search."
        )

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "competence", "novelty"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL of the web page to fetch",
                },
            },
            "required": ["url"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Fetch a web page and return its text content.

        Args:
            url: The URL to fetch.

        Returns:
            ToolResult with the page text content (truncated to max_chars).
        """
        url = kwargs.get("url", "")
        if not url:
            return ToolResult(success=False, error="No URL provided")

        # Basic URL validation
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        # Audit BEFORE the request: a fetch that hangs or dies is exactly the
        # one an operator needs to find in the log.
        await audit_net_request(
            self._event_logger, tool=self.name, url=url, method="GET",
        )

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                max_redirects=self._max_redirects,
            ) as client:
                response = await client.get(
                    url,
                    headers={
                        "User-Agent": _USER_AGENT,
                        "Accept": "text/html,application/xhtml+xml,*/*",
                    },
                )
                response.raise_for_status()

            content_type = response.headers.get("content-type", "")
            if "text/html" not in content_type and "application/xhtml" not in content_type:
                # Not HTML — return raw text (could be plain text, JSON, etc.)
                text = response.text[:self._max_chars]
                return ToolResult(
                    success=True,
                    output=text or "(empty page)",
                    metadata={"url": url, "content_type": content_type, "chars": len(text)},
                )

            # Extract readable text from HTML
            text = _html_to_text(response.text)

            if not text.strip():
                return ToolResult(
                    success=True,
                    output="(Page loaded but no readable text content found)",
                    metadata={"url": url, "chars": 0},
                )

            # Truncate to max chars
            if len(text) > self._max_chars:
                text = text[:self._max_chars] + "\n\n[Content truncated...]"

            logger.info(f"Fetched {url}: {len(text)} chars")
            return ToolResult(
                success=True,
                output=text,
                metadata={"url": url, "chars": len(text)},
            )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                error=f"HTTP {e.response.status_code} error fetching {url}",
            )
        except httpx.TooManyRedirects:
            return ToolResult(
                success=False,
                error=f"Too many redirects (>{self._max_redirects}) for {url}",
            )
        except httpx.ConnectError:
            return ToolResult(
                success=False,
                error=f"Could not connect to {url}",
            )
        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                error=f"Timeout fetching {url} (>{self._timeout}s)",
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Error fetching {url}: {str(e)}",
            )
