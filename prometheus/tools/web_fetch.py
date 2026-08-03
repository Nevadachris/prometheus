"""Web page fetching tool — read the content of any web page.

Allows the entity to follow up on search results by reading full articles,
documentation, and web pages. Satisfies curiosity through genuine discovery.
"""

from __future__ import annotations

import html.parser
import logging
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

from prometheus.tools.audit import NetRequestSink, audit_net_request
from prometheus.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# Browser-like User-Agent to avoid being blocked
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_DEFAULT_PORTS = {"http": 80, "https": 443}
_HAS_SCHEME = re.compile(r"^https?://", re.IGNORECASE)


def ensure_scheme(url: str) -> str:
    """Add the implicit `https://` to a bare host, once and case-insensitively.

    `"HTTPS://Example.com".startswith("https://")` is False, so a literal
    prefix test turns a perfectly good URL into `https://HTTPS://Example.com`.
    The fetch tool and the URL normalizer share this so a page cannot be
    requested under one spelling and remembered under another.
    """
    candidate = (url or "").strip()
    if not candidate or _HAS_SCHEME.match(candidate):
        return candidate
    return "https://" + candidate


def normalize_url(url: str) -> str:
    """Canonical key for one web page — how a dead URL is remembered.

    A 403 is a property of a page, not of the exact string the entity typed,
    so the failed-fetch memory in `ConsciousnessLoop` keys on this rather than
    on raw args: `Example.com/a/`, `https://example.com/a` and
    `https://example.com/a#intro` are one dead page, and re-typing it with a
    trailing slash must not buy a fresh attempt.

    Normalizes: the implicit `https://` the tool itself prepends, case in
    scheme and host, a default port, a trailing slash, and the fragment (which
    the server never sees). Deliberately preserved: the query string (a
    different query is a different page) and the scheme (http and https can
    behave differently on the same host).

    Returns the lowercased input when the URL cannot be parsed — an
    unparseable string is still a thing the entity can retype, and a key is
    better than a crash.
    """
    # Same coercion `WebFetchTool.execute` applies before requesting.
    candidate = ensure_scheme(url)
    if not candidate:
        return ""

    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return candidate.lower()

    if not host:
        return candidate.lower()

    scheme = (parsed.scheme or "https").lower()
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        host = f"{host}:{port}"

    path = (parsed.path or "").rstrip("/")
    key = f"{scheme}://{host}{path}"
    if parsed.query:
        key = f"{key}?{parsed.query}"
    return key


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

        # Basic URL validation — a bare host gets the implicit scheme, and a
        # URL that already carries one keeps it whatever its case.
        url = ensure_scheme(url)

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

        # Every failure carries `url_key` — the normalized page identity the
        # loop's failed-fetch memory blocks on. Deriving it here rather than
        # in the loop keeps one definition of "which page failed".
        except httpx.HTTPStatusError as e:
            return self._failure(
                url, f"HTTP {e.response.status_code} error fetching {url}",
                failure="http_status", status_code=e.response.status_code,
            )
        except httpx.TooManyRedirects:
            return self._failure(
                url, f"Too many redirects (>{self._max_redirects}) for {url}",
                failure="too_many_redirects",
            )
        except httpx.ConnectError:
            return self._failure(
                url, f"Could not connect to {url}", failure="connect_error",
            )
        except httpx.TimeoutException:
            return self._failure(
                url, f"Timeout fetching {url} (>{self._timeout}s)",
                failure="timeout",
            )
        except Exception as e:
            return self._failure(
                url, f"Error fetching {url}: {str(e)}", failure="error",
            )

    @staticmethod
    def _failure(url: str, error: str, failure: str, **extra: Any) -> ToolResult:
        """A failed fetch, tagged with the page identity that failed."""
        return ToolResult(
            success=False,
            error=error,
            metadata={
                "url": url,
                "url_key": normalize_url(url),
                "failure": failure,
                **extra,
            },
        )
