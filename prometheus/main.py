"""Entry point for Prometheus — starts the cognitive engine and API server."""

import argparse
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
    from prometheus.config import load_config

    config = load_config(args.config)

    if args.host:
        config.server.host = args.host
    if args.port:
        config.server.port = args.port

    print(f"Starting Prometheus ({config.identity.name})...")
    print(f"LLM Provider: {config.llm.provider} ({config.llm.model})")
    print(f"Server: {config.server.host}:{config.server.port}")
    print("---")
    print("Phase 1 complete — server infrastructure ready.")
    print("Full consciousness loop will be built in Phase 4.")


if __name__ == "__main__":
    cli()
