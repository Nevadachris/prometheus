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

from prometheus.config import PrometheusConfig, resolve_background_llm_config
from prometheus.core.consciousness import ConsciousnessLoop
from prometheus.core.drives import DriveSystem
from prometheus.core.emotions import EmotionSystem
from prometheus.core.identity import Identity
from prometheus.memory.working import WorkingMemory
from prometheus.memory.episodic import EpisodicMemory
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
        self.llm: Any = None
        self.background_llm: Any = None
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

        # Event system
        self.event_bus = EventBus(namespace="prometheus")
        self.event_logger = EventLogger(log_path=config.logging.event_log_path)

        # LLM providers. The foreground mind (thoughts, decisions, chat) and
        # the background mind (dreams, consolidation, identity reflection) get
        # separate handles so a long background generation cannot occupy the
        # endpoint the loop is waiting on. With no `llm.background` block
        # configured the two resolve to the same settings, and one provider is
        # shared rather than two being opened against one endpoint.
        llm = create_provider(config.llm)
        self.llm = llm
        if config.llm.prewarm:
            await self._prewarm_llm(llm)

        background_llm = llm
        if config.llm.background is not None:
            background_config = resolve_background_llm_config(config.llm)
            background_llm = create_provider(background_config)
            logger.info(
                "Background mind endpoint: %s (%s)",
                background_config.base_url or "provider default",
                background_config.model,
            )
            if background_config.prewarm:
                await self._prewarm_llm(background_llm, background_config.model)
        self.background_llm = background_llm

        # Memory systems
        episodic = EpisodicMemory(db_path=config.memory.episodic_db_path)
        semantic = SemanticMemory(db_path=config.memory.semantic_db_path)

        # Tool registry
        tool_registry = ToolRegistry()
        tool_registry.register(WebSearchTool(
            brave_api_key=config.search.brave_api_key,
            max_results=config.search.max_results,
            country=config.search.country,
            search_lang=config.search.search_lang,
        ))
        tool_registry.register(WebFetchTool(
            max_chars=config.search.fetch_max_chars,
        ))
        tool_registry.register(FileReadTool())
        tool_registry.register(FileWriteTool())
        tool_registry.register(CodeExecutorTool())
        tool_registry.register(JournalTool())
        tool_registry.register(APICallerTool())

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
        logger.info("Prometheus is alive.")

    async def _prewarm_llm(self, llm: Any, model: str | None = None) -> None:
        """Issue a tiny generation so a local model loads into VRAM before the
        first real tick (which would otherwise risk a cold-load timeout)."""
        from prometheus.llm.base import Message, MessageRole

        model = model or self.config.llm.model
        try:
            logger.info("Pre-warming LLM (%s)...", model)
            await llm.generate(
                [Message(role=MessageRole.USER, content="ping")],
                max_tokens=1,
            )
            logger.info("LLM pre-warm complete.")
        except Exception:
            logger.warning("LLM pre-warm failed (continuing anyway)", exc_info=True)

    async def _shutdown(self) -> None:
        """Stop the consciousness loop and clean up."""
        logger.info("Shutting down Prometheus...")

        if self.consciousness:
            await self.consciousness.stop()

        # Close LLM handles. The background provider is only a distinct object
        # when an `llm.background` block was configured; deduplicate so a
        # shared provider is not closed twice.
        providers = [self.llm]
        if self.background_llm is not None and self.background_llm is not self.llm:
            providers.insert(0, self.background_llm)
        for provider in providers:
            if provider is None:
                continue
            try:
                await provider.close()
            except Exception:
                logger.warning("LLM provider close failed", exc_info=True)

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
