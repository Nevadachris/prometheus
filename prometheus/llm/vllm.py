"""vLLM (remote, OpenAI-compatible) LLM provider.

Inference lives on a separate machine: two independent single-GPU vLLM
instances serving an OpenAI-compatible API, reached over Tailscale. Agency
stays on the LXC — this provider is the entity's only remote reach, and it is
deliberately dumb about the network.

CONTAINMENT — read before editing:
    This provider talks to exactly ONE host: the base URL in its config. It
    performs no discovery, no port probing, no fallback URLs and no requests to
    any address it was not configured with. The health check hits
    ``<base_url>/models``; generation hits ``<base_url>/chat/completions``.
    Nothing else. Adding "helpful" network reach here is a hard-constraint
    violation, not a feature.

Structured output uses a two-tier defense, mirroring the Ollama provider: vLLM's
``guided_json`` constrained decoding first (the request-body equivalent of the
OpenAI client's ``extra_body``), then ``response_format={"type": "json_object"}``
plus the schema in the prompt. A silent structured-output failure is what makes
the entity passive, so both tiers are logged and the path taken is recorded.
"""

import asyncio
import json
import logging
import time
from typing import Any

import httpx

from prometheus.config import LLMConfig
from prometheus.llm.base import LLMProvider, LLMResponse, Message, MessageRole

logger = logging.getLogger(__name__)

# Retry delays (seconds) for transient connection / 5xx errors — copied from the
# Ollama provider deliberately, so both local and remote inference degrade the
# same way. vLLM refuses connections and 503s while it loads weights, which is
# safe to retry. Read timeouts are NOT retried (a slow generation is legitimate,
# and retrying it doubles the load on a GPU that is already busy).
_RETRY_DELAYS = [2, 5, 10]

_DEFAULT_BASE_URL = "http://localhost:8000/v1"


def normalize_base_url(raw: str | None) -> str:
    """Normalize a configured base URL to the OpenAI API root (``.../v1``).

    Accepts ``http://host:8000`` and ``http://host:8000/v1`` (with or without a
    trailing slash) and returns the form request paths are appended to. This is
    string normalization of a CONFIGURED url — it never invents a host.
    """
    url = (raw or _DEFAULT_BASE_URL).strip().rstrip("/")
    if not url:
        url = _DEFAULT_BASE_URL
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


class VLLMProvider(LLMProvider):
    """LLM provider for a remote vLLM server (OpenAI-compatible API).

    One instance == one endpoint. The foreground mind gets the endpoint from
    ``llm.primary``; the background mind gets ``llm.background``. They are never
    tensor-parallel siblings — two independent single-GPU servers, by design.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.role = config.role or "primary"
        self.base_url = normalize_base_url(config.base_url)

        headers = {"Content-Type": "application/json"}
        if config.api_key:
            # vLLM's `--api-key` uses the OpenAI bearer scheme.
            headers["Authorization"] = f"Bearer {config.api_key}"
        self.client = httpx.AsyncClient(timeout=config.timeout, headers=headers)

        # Provenance for structured decoding, the provider's analogue of a
        # decision's `parse_path`: "guided_json" | "json_object_fallback".
        self.last_structured_path: str | None = None
        # Latches false when the server rejects `guided_json` outright (older or
        # newer vLLM builds that renamed the field). Without this, every decision
        # for the rest of the run would burn a round trip rediscovering that.
        self._guided_json_supported = True

    # ── Request building ──────────────────────────────────────────────────

    def _build_payload(
        self,
        messages: list[Message],
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        """Build the chat-completions body from config + per-call overrides."""
        core: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": msg.role.value, "content": msg.content} for msg in messages
            ],
            "temperature": (
                temperature if temperature is not None else self.config.temperature
            ),
            "max_tokens": (
                max_tokens if max_tokens is not None else self.config.max_tokens
            ),
            "stream": False,
        }
        # Sampler knobs the dedicated fields don't cover (top_p, top_k,
        # repetition_penalty, ...) ride along; core fields always win.
        return {**self.config.extra_params, **core}

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        """Pull assistant text out of a chat-completions response.

        Empty content is the failure mode that silently makes the entity
        passive, so two non-text shapes are recovered rather than dropped:
        native tool calls (serialized so the loop's tool-intent detection can
        still see them) and reasoning-parser output that landed in
        ``reasoning_content``.
        """
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content") or ""
        if not content and message.get("tool_calls"):
            content = json.dumps({"tool_calls": message["tool_calls"]})
        if not content and message.get("reasoning_content"):
            content = message["reasoning_content"]
        return content

    # ── Generation ────────────────────────────────────────────────────────

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response from the configured vLLM endpoint."""
        payload = self._build_payload(messages, temperature, max_tokens)
        started = time.monotonic()
        data = await self._request_with_retry("POST", "/chat/completions", payload)
        self._log_call("text", "freeform", started, data)

        usage = data.get("usage") or {}
        return LLMResponse(
            content=self._extract_content(data),
            model=data.get("model", self.config.model),
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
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
        """Generate a structured JSON response, guided decoding first.

        Tier 1 is vLLM's ``guided_json``: the server constrains decoding to the
        schema, which is the real defense against parse failures. Tier 2 —
        ``response_format={"type": "json_object"}`` plus the schema restated in
        the prompt — covers servers built without a guided-decoding backend or
        with the field under a different name. If tier 2 also fails to parse,
        the exception propagates: the decision engine's freeform fallback is the
        next line of defense and records `parse_path` accordingly.
        """
        if self._guided_json_supported:
            try:
                payload = self._build_payload(messages, temperature, max_tokens)
                payload["guided_json"] = schema
                started = time.monotonic()
                data = await self._request_with_retry("POST", "/chat/completions", payload)
                parsed = self._parse_json(self._extract_content(data))
                self.last_structured_path = "guided_json"
                self._log_call("structured", "guided_json", started, data)
                return parsed
            except (json.JSONDecodeError, httpx.HTTPStatusError, KeyError, TypeError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500:
                    # The endpoint doesn't accept guided_json at all. Stop paying
                    # a round trip per decision to rediscover that.
                    self._guided_json_supported = False
                    logger.warning(
                        "[vllm:%s] endpoint rejected guided_json (HTTP %s); using "
                        "response_format=json_object for the rest of this run",
                        self.role, status,
                    )
                else:
                    logger.warning(
                        "[vllm:%s] guided_json decode failed (%s); retrying with "
                        "json_object + schema instruction", self.role, exc,
                    )

        augmented = list(messages)
        augmented.append(Message(
            role=MessageRole.USER,
            content=(
                f"Respond with valid JSON matching this schema:\n"
                f"```json\n{json.dumps(schema, indent=2)}\n```\n"
                f"Output ONLY the JSON, no other text."
            ),
        ))
        payload = self._build_payload(augmented, temperature, max_tokens)
        payload["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        data = await self._request_with_retry("POST", "/chat/completions", payload)
        parsed = self._parse_json(self._extract_content(data))
        self.last_structured_path = "json_object_fallback"
        self._log_call("structured", "json_object_fallback", started, data)
        return parsed

    def _log_call(
        self, kind: str, path: str, started: float, data: dict[str, Any],
    ) -> None:
        """Greppable per-call INFO line — the provider's tick summary.

        `path` is this subsystem's provenance field, the analogue of a
        decision's `parse_path`: which decoding route produced this answer.
        """
        usage = data.get("usage") or {}
        logger.info(
            "[vllm:%s] %s ok path=%s latency_ms=%s in=%s out=%s model=%s",
            self.role, kind, path,
            round((time.monotonic() - started) * 1000, 1),
            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
            self.config.model,
        )

    # ── Startup checks (configured base URL only) ─────────────────────────

    async def health_check(self) -> dict[str, Any]:
        """Check the CONFIGURED endpoint is up and serving the configured model.

        Hits ``<base_url>/models`` and nothing else — this is a check, not a
        discovery mechanism. Never raises: a dead endpoint at boot must not stop
        the entity from waking up, because ticks retry and the operator may be
        mid-restart on the inference host.
        """
        started = time.monotonic()
        result: dict[str, Any] = {
            "endpoint": self.role,
            "base_url": self.base_url,
            "model": self.config.model,
            "ok": False,
            "model_available": None,
            "models": [],
            "latency_ms": 0.0,
            "error": None,
        }
        try:
            data = await self._request_with_retry("GET", "/models", None)
            served = [
                entry.get("id") for entry in (data.get("data") or [])
                if isinstance(entry, dict) and entry.get("id")
            ]
            result["ok"] = True
            result["models"] = served
            result["model_available"] = self.config.model in served if served else None
        except Exception as exc:  # noqa: BLE001 — health checks never raise
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["latency_ms"] = round((time.monotonic() - started) * 1000, 1)

        if result["ok"] and result["model_available"] is False:
            logger.warning(
                "[vllm:%s] health ok but model '%s' not served by %s (serving: %s)",
                self.role, self.config.model, self.base_url,
                ", ".join(result["models"]) or "nothing",
            )
        elif result["ok"]:
            logger.info(
                "[vllm:%s] health ok url=%s model=%s latency_ms=%s",
                self.role, self.base_url, self.config.model, result["latency_ms"],
            )
        else:
            logger.error(
                "[vllm:%s] health FAILED url=%s error=%s (booting anyway; ticks retry)",
                self.role, self.base_url, result["error"],
            )
        return result

    async def prewarm(self) -> bool:
        """Issue a one-token generation so the model is resident before tick 1.

        Never raises — a cold model is a slow first tick, not a dead entity.
        """
        started = time.monotonic()
        try:
            await self.generate(
                [Message(role=MessageRole.USER, content="ping")], max_tokens=1,
            )
            logger.info(
                "[vllm:%s] prewarm ok model=%s latency_ms=%s",
                self.role, self.config.model,
                round((time.monotonic() - started) * 1000, 1),
            )
            return True
        except Exception:
            logger.warning(
                "[vllm:%s] prewarm failed (continuing anyway)", self.role, exc_info=True,
            )
            return False

    # ── Transport ─────────────────────────────────────────────────────────

    async def _request_with_retry(
        self, method: str, path: str, payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Send a request to the configured endpoint, retrying transient failures.

        Retries connection errors and 5xx (the inference host restarting, or
        vLLM still loading weights). Never retries read timeouts or 4xx: a slow
        generation is legitimate, and a rejected request will be rejected again.
        """
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None
        for attempt, delay in enumerate([0] + _RETRY_DELAYS):  # first attempt: no delay
            if delay:
                logger.warning(
                    "[vllm:%s] request failed (%s), retrying in %ds (attempt %d/%d)",
                    self.role, last_exc, delay, attempt, len(_RETRY_DELAYS),
                )
                await asyncio.sleep(delay)
            try:
                started = time.monotonic()
                response = await self.client.request(method, url, json=payload)
                if response.status_code >= 500:
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    continue
                response.raise_for_status()
                data = response.json()
                logger.debug(
                    "[vllm:%s] %s %s ok latency_ms=%s",
                    self.role, method, path,
                    round((time.monotonic() - started) * 1000, 1),
                )
                return data
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                last_exc = e
                continue
        # All retries exhausted
        raise last_exc  # type: ignore[misc]

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Strip markdown fences and parse JSON (safety net for unconstrained output)."""
        text = (text or "").strip()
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
