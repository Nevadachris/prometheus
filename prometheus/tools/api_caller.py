"""API caller tool — generic HTTP API interaction.

Allows the entity to make HTTP requests to external APIs,
satisfying curiosity and competence drives.
"""

from __future__ import annotations

from typing import Any

import httpx

from prometheus.tools.audit import NetRequestSink, audit_net_request
from prometheus.tools.base import BaseTool, ToolResult


class APICallerTool(BaseTool):
    """Make HTTP requests to external APIs.

    Supports GET and POST requests with configurable timeout
    and response size limits.
    """

    def __init__(
        self,
        timeout: float = 15.0,
        max_response_size: int = 10000,
        allowed_domains: list[str] | None = None,
        event_logger: NetRequestSink | None = None,
    ) -> None:
        self._timeout = timeout
        self._max_response_size = max_response_size
        self._allowed_domains = allowed_domains
        # Outbound audit sink: every call emits `net_request` with the full URL
        # before the connection opens (docs/OPERATIONS.md).
        self._event_logger = event_logger

    @property
    def name(self) -> str:
        return "api_call"

    @property
    def description(self) -> str:
        return "Make HTTP requests to external APIs"

    @property
    def drives(self) -> list[str]:
        return ["curiosity", "competence"]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to request",
                },
                "method": {
                    "type": "string",
                    "description": "HTTP method (GET or POST)",
                    "enum": ["GET", "POST"],
                },
                "headers": {
                    "type": "object",
                    "description": "Optional HTTP headers",
                },
                "body": {
                    "type": "string",
                    "description": "Optional request body (for POST)",
                },
            },
            "required": ["url"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Make an HTTP request.

        Args:
            url: The URL to request.
            method: HTTP method (GET or POST). Defaults to GET.
            headers: Optional HTTP headers dict.
            body: Optional request body for POST requests.

        Returns:
            ToolResult with response body or error.
        """
        url = kwargs.get("url", "")
        if not url:
            return ToolResult(success=False, error="No URL provided")

        method = kwargs.get("method", "GET").upper()
        if method not in ("GET", "POST"):
            return ToolResult(success=False, error=f"Unsupported method: {method}")

        # Domain allowlist check
        if self._allowed_domains:
            from urllib.parse import urlparse

            parsed = urlparse(url)
            if parsed.hostname not in self._allowed_domains:
                return ToolResult(
                    success=False,
                    error=f"Domain not allowed: {parsed.hostname}",
                )

        headers = kwargs.get("headers", {})
        body = kwargs.get("body", "")

        # Audit BEFORE the request, and after the allowlist gate — so every
        # `net_request` event corresponds to a connection the entity really
        # opened. Headers and body are deliberately not recorded: they can
        # carry credentials, and the audit's job is the destination.
        await audit_net_request(
            self._event_logger, tool=self.name, url=url, method=method,
        )

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                if method == "GET":
                    response = await client.get(url, headers=headers)
                else:
                    response = await client.post(
                        url, headers=headers, content=body,
                    )

                response.raise_for_status()
                content = response.text[:self._max_response_size]
                if len(response.text) > self._max_response_size:
                    content += "\n... (truncated)"

                return ToolResult(
                    success=True,
                    output=content,
                    metadata={
                        "url": url,
                        "method": method,
                        "status_code": response.status_code,
                        "content_length": len(response.text),
                    },
                )

        except httpx.TimeoutException:
            return ToolResult(success=False, error=f"Request timed out: {url}")
        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                error=f"HTTP {e.response.status_code}: {e.response.text[:500]}",
                metadata={"status_code": e.response.status_code},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Request failed: {str(e)}")
