"""FastAPI application — HTTP + WebSocket server for Prometheus.

Provides REST endpoints for entity state, chat, memories, and config,
plus a WebSocket endpoint for real-time consciousness state streaming.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from prometheus.config import LLMConfig, PrometheusConfig
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.drives import DriveSystem
from prometheus.core.emotions import EmotionSystem
from prometheus.core.identity import Identity
from prometheus.memory.working import WorkingMemory
from prometheus.memory.episodic import EpisodicMemory
from prometheus.memory.onnx_threads import configure_onnx_threads
from prometheus.memory.semantic import SemanticMemory
from prometheus.memory.procedural import ProceduralMemory
from prometheus.tools.registry import ToolRegistry
from prometheus.tools.web_search import WebSearchTool
from prometheus.tools.web_fetch import WebFetchTool
from prometheus.tools.file_system import FileReadTool, FileWriteTool
from prometheus.tools.code_executor import CodeExecutorTool
from prometheus.tools.journal import JournalTool
from prometheus.tools.api_caller import APICallerTool
from prometheus.tools.shell import ShellTool
from prometheus.events.bus import EventBus
from prometheus.events.logger import EventLogger
from prometheus.llm import create_provider

logger = logging.getLogger(__name__)


class PrometheusApp:
    """Wraps the FastAPI app and manages all cognitive subsystems."""

    def __init__(self, config: PrometheusConfig) -> None:
        self.config = config
        self.consciousness: ConsciousnessLoop | None = None
        self.event_bus: EventBus | None = None
        self.event_logger: EventLogger | None = None
        self.llm: Any | None = None
        self.background_llm: Any | None = None
        # Resolved endpoints: the foreground mind runs on `primary`; the
        # background mind runs on `background`, which falls back to the primary
        # endpoint when it isn't configured separately.
        self.primary_llm_config = config.llm.resolve_primary()
        self.background_llm_config = config.llm.resolve_background()
        self.app = self._create_app()

    def _create_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            await self._startup()
            yield
            await self._shutdown()

        app = FastAPI(
            title="Prometheus",
            description="Cognitive Architecture for Autonomous Digital Beings",
            version="0.1.0",
            lifespan=lifespan,
        )

        app.add_middleware(
            CORSMiddleware,
            allow_origins=self.config.server.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Store reference on app for route access
        app.state.prometheus = self

        # Import and include routers
        from prometheus.api.routes import router
        from prometheus.api.websocket import ws_router

        app.include_router(router, prefix="/api")
        app.include_router(ws_router, prefix="/ws")

        return app

    async def _startup(self) -> None:
        """Initialize all cognitive systems and start the consciousness loop."""
        logger.info("Starting Prometheus cognitive engine...")

        config = self.config

        # Event system. With rotation on, this boot gets its own log file
        # beside the configured path, so a night of restarts leaves one file
        # per run rather than one file containing all of them; the first line
        # of the file says which boot wrote it.
        self.event_bus = EventBus(namespace="prometheus")
        self.event_logger = EventLogger(
            log_path=config.logging.event_log_path,
            rotate_per_boot=config.logging.rotate_per_boot,
        )
        logger.info(
            "[events] writing this boot's events to %s (rotate_per_boot=%s)",
            self.event_logger.path, config.logging.rotate_per_boot,
        )
        await self.event_logger.log_opened()

        # LLM providers, one per resolved endpoint. The foreground mind
        # (thoughts, decisions, chat) runs on `primary`; the background mind
        # (dreams, consolidation, identity reflection) runs on `background`, so
        # a long background generation cannot occupy the endpoint the loop is
        # waiting on. Both configs come from `LLMConfig.resolve_*()` — never
        # from the raw `llm` block, which is the shared-defaults container.
        primary_cfg = self.primary_llm_config
        background_cfg = self.background_llm_config
        logger.info(
            "[llm] primary provider=%s model=%s url=%s | background provider=%s "
            "model=%s url=%s%s",
            primary_cfg.provider, primary_cfg.model, primary_cfg.base_url or "default",
            background_cfg.provider, background_cfg.model,
            background_cfg.base_url or "default",
            "" if config.llm.has_distinct_background() else " (inherited from primary)",
        )

        llm = self.llm = create_provider(primary_cfg)
        await self._health_check_llm(llm, primary_cfg)
        if primary_cfg.prewarm:
            await self._prewarm_llm(llm, primary_cfg)

        # Only open a second client when `llm.background` names a distinct
        # endpoint. Without one the resolved configs are identical, so the two
        # minds share the provider object rather than opening two connections
        # against the same server.
        if config.llm.has_distinct_background():
            background_llm = create_provider(background_cfg)
            await self._health_check_llm(background_llm, background_cfg)
            if background_cfg.prewarm:
                await self._prewarm_llm(background_llm, background_cfg)
        else:
            background_llm = llm
        self.background_llm = background_llm

        # Memory systems. The thread count has to be set before anything
        # creates an ONNX session — ChromaDB builds one lazily for its
        # embedding model, and onnxruntime's default writes a failed affinity
        # plan to stderr for every worker thread inside a container.
        configure_onnx_threads(config.memory.onnx_intra_op_threads)
        episodic = EpisodicMemory(db_path=config.memory.episodic_db_path)
        semantic = SemanticMemory(db_path=config.memory.semantic_db_path)

        # Tool registry. Every tool that reaches the network is handed the
        # event logger: each one emits a `net_request` event with the full URL
        # before the request leaves, which is the entity's egress audit
        # (docs/OPERATIONS.md). A network tool registered without it is a hole
        # in that audit, so `test_safety.py` asserts this wiring.
        tool_registry = ToolRegistry()
        tool_registry.register(WebSearchTool(
            brave_api_key=config.search.brave_api_key,
            max_results=config.search.max_results,
            country=config.search.country,
            search_lang=config.search.search_lang,
            event_logger=self.event_logger,
        ))
        tool_registry.register(WebFetchTool(
            max_chars=config.search.fetch_max_chars,
            event_logger=self.event_logger,
        ))
        tool_registry.register(FileReadTool())
        tool_registry.register(FileWriteTool())
        tool_registry.register(CodeExecutorTool())
        tool_registry.register(JournalTool())
        tool_registry.register(APICallerTool(event_logger=self.event_logger))

        # Conditionally register shell tool if VM access is enabled
        if config.vm.enabled:
            tool_registry.register(ShellTool(
                ssh_host=config.vm.ssh_host,
                ssh_user=config.vm.ssh_user,
                ssh_key_path=config.vm.ssh_key_path,
                ssh_port=config.vm.ssh_port,
                timeout=config.vm.timeout,
                max_output_chars=config.vm.max_output_chars,
            ))

        # Consciousness loop
        self.consciousness = ConsciousnessLoop(
            config=config,
            llm=llm,
            event_bus=self.event_bus,
            event_logger=self.event_logger,
            episodic_memory=episodic,
            semantic_memory=semantic,
            tool_registry=tool_registry,
            background_llm=background_llm,
        )

        await self.consciousness.start()
        if self.consciousness.halted_by_kill_file:
            # The brake was on at boot, so the loop never started. The API
            # stays up so the operator can inspect state and `GET /api/safety`
            # can say why nothing is ticking.
            logger.error(
                "[safety] Prometheus booted HALTED — %s exists. Remove it and "
                "restart to resume; the API is up for inspection meanwhile.",
                config.safety.kill_file_path,
            )
        else:
            logger.info("Prometheus is alive.")

    async def _health_check_llm(self, llm: Any, endpoint: LLMConfig) -> None:
        """Check a provider's configured endpoint, if it supports checking.

        Never fatal: the inference host may be mid-restart, and ticks retry.
        The result is logged and emitted as a `llm.health` event so a boot that
        started against a dead endpoint is explicable after the fact.
        """
        health_check = getattr(llm, "health_check", None)
        if health_check is None:
            return

        try:
            result = await health_check()
        except Exception as exc:  # noqa: BLE001 — a check must not stop the boot
            logger.warning("LLM health check raised (continuing anyway)", exc_info=True)
            result = {
                "endpoint": endpoint.role, "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        if self.event_logger:
            await self.event_logger.log(
                event_type="llm.health",
                data={"provider": endpoint.provider, "model": endpoint.model, **result},
                outcome="ok" if result.get("ok") else "failed",
            )

    async def _prewarm_llm(self, llm: Any, endpoint: LLMConfig) -> None:
        """Issue a tiny generation so the model loads into VRAM before the
        first real tick (which would otherwise risk a cold-load timeout)."""
        from prometheus.llm.base import Message, MessageRole

        logger.info("Pre-warming LLM (%s)...", endpoint.model)
        prewarm = getattr(llm, "prewarm", None)
        if prewarm is not None:
            ok = await prewarm()
        else:
            ok = True
            try:
                await llm.generate(
                    [Message(role=MessageRole.USER, content="ping")],
                    max_tokens=1,
                )
                logger.info("LLM pre-warm complete.")
            except Exception:
                ok = False
                logger.warning("LLM pre-warm failed (continuing anyway)", exc_info=True)

        if self.event_logger:
            await self.event_logger.log(
                event_type="llm.prewarm",
                data={
                    "endpoint": endpoint.role,
                    "provider": endpoint.provider,
                    "model": endpoint.model,
                },
                outcome="ok" if ok else "failed",
            )

    async def _shutdown(self) -> None:
        """Stop the consciousness loop and clean up."""
        logger.info("Shutting down Prometheus...")

        if self.consciousness:
            await self.consciousness.stop()

        # Release the connections to the inference host. Never fatal: shutdown
        # must finish even if the endpoint is already gone. The background
        # handle is only a distinct object when `llm.background` named its own
        # endpoint, so dedupe by identity to avoid closing a shared provider
        # twice.
        closed: list[Any] = []
        for provider in (self.background_llm, self.llm):
            if provider is None or any(provider is done for done in closed):
                continue
            closed.append(provider)
            try:
                await provider.close()
            except Exception:
                logger.warning("Closing the LLM provider failed", exc_info=True)
        self.llm = None
        self.background_llm = None

        if self.event_logger:
            await self.event_logger.close()

        logger.info("Prometheus shut down.")


def create_app(config: PrometheusConfig | None = None) -> FastAPI:
    """Create a configured FastAPI application.

    Args:
        config: Prometheus configuration. Uses defaults if not provided.

    Returns:
        FastAPI application instance.
    """
    if config is None:
        config = PrometheusConfig()

    prometheus = PrometheusApp(config)
    return prometheus.app
