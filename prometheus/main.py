"""Entry point for Prometheus — starts the cognitive engine and API server."""

import argparse
import logging
import sys
from pathlib import Path


def cli() -> None:
    """Command-line interface for Prometheus."""
    parser = argparse.ArgumentParser(
        prog="prometheus",
        description="Prometheus — Cognitive Architecture for Autonomous Digital Beings",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Start command
    start_parser = subparsers.add_parser("start", help="Start the Prometheus server")
    start_parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    start_parser.add_argument(
        "--host",
        default=None,
        help="Override server host",
    )
    start_parser.add_argument(
        "--port", "-p",
        type=int,
        default=None,
        help="Override server port",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "start":
        _start_server(args)


def _start_server(args: argparse.Namespace) -> None:
    """Start the Prometheus server with the consciousness loop."""
    import uvicorn

    from prometheus.config import load_config
    from prometheus.api.server import create_app

    config = load_config(args.config)

    if args.host:
        config.server.host = args.host
    if args.port:
        config.server.port = args.port

    # Configure logging
    log_level = config.logging.level.upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    primary = config.llm.resolve_primary()
    background = config.llm.resolve_background()

    print(f"Starting Prometheus ({config.identity.name})...")
    print(f"Foreground mind: {primary.provider} ({primary.model}) "
          f"@ {primary.base_url or 'provider default'}")
    print(f"Background mind: {background.provider} ({background.model}) "
          f"@ {background.base_url or 'provider default'}"
          f"{'' if config.llm.has_distinct_background() else ' [inherited]'}")
    print(f"Server: http://{config.server.host}:{config.server.port}")
    print(f"WebSocket: ws://{config.server.host}:{config.server.port}/ws/consciousness")
    if config.safety.kill_file_enabled:
        print(f"Manual brake: touch {config.safety.kill_file_path} "
              f"(snapshots state and halts cleanly; see docs/OPERATIONS.md)")
    print(f"Action limit: {config.safety.max_actions_per_hour} meaningful actions "
          f"per {config.safety.window_seconds:.0f}s"
          f"{'' if config.safety.rate_limit_enabled else ' [NOT ENFORCED]'}")
    print("---")

    app = create_app(config)

    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        log_level=log_level.lower(),
    )


if __name__ == "__main__":
    cli()
