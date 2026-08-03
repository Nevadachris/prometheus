"""Entry point for Prometheus — starts the cognitive engine and API server."""

import argparse
import logging
import sys

# What `prometheus analyze` reads when told nothing else. One glob covers both
# eras: `logs/events-<boot stamp>.jsonl` for a rotated deployment, and a
# pre-rotation `logs/events.jsonl` for an archived run.
DEFAULT_LOG_PATTERN = "logs/events*.jsonl"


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
        help=(
            "Override the API bind address (config: server.host, default "
            "127.0.0.1). The API is unauthenticated — see docs/OPERATIONS.md"
        ),
    )
    start_parser.add_argument(
        "--port", "-p",
        type=int,
        default=None,
        help="Override server port",
    )

    # Analyze command — the run statistics every observation writeup and the
    # host-side watchdog are audited against (see docs/observations/README.md
    # and docs/OPERATIONS.md). The computations live in `prometheus.analysis`;
    # this is only the wrapper.
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Compute a run's statistics from its JSONL event log",
    )
    analyze_parser.add_argument(
        "event_log",
        nargs="*",
        default=None,
        help=(
            "JSONL event logs to analyze: paths, globs (quoted or not) or a "
            "directory of them. Logs rotate per boot, so several files are "
            "normal — they are merged chronologically into one report. "
            f"Default: {DEFAULT_LOG_PATTERN}, which matches both the rotated "
            "files and a pre-rotation logs/events.jsonl."
        ),
    )
    analyze_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the full analysis as JSON instead of a text report",
    )
    analyze_parser.add_argument(
        "--since",
        default=None,
        help=(
            "Only analyze the last window of the logs — a duration (90s, 30m, "
            "4h, 2d) or an ISO-8601 timestamp. This is the watchdog's window."
        ),
    )
    analyze_parser.add_argument(
        "--series-points",
        type=int,
        default=60,
        help="Maximum samples per drive trajectory (default: 60)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "start":
        _start_server(args)
    elif args.command == "analyze":
        sys.exit(_analyze(args))


def _analyze(args: argparse.Namespace) -> int:
    """Run the analysis over an event log and print it.

    Returns:
        Process exit code — 0 on success, 1 when the log cannot be read.
    """
    import json
    import time
    from datetime import datetime

    from prometheus.analysis import (
        analyze_files, format_report, parse_duration, resolve_log_paths,
    )

    since: float | None = None
    if args.since:
        try:
            since = time.time() - parse_duration(args.since)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
            except ValueError:
                print(
                    f"error: --since must be a duration (90s, 30m, 4h, 2d) or an "
                    f"ISO-8601 timestamp, not {args.since!r}",
                    file=sys.stderr,
                )
                return 1
            since = parsed.timestamp()

    patterns = args.event_log or [DEFAULT_LOG_PATTERN]
    missing: list[str] = []
    log_paths = resolve_log_paths(patterns, missing=missing)
    if not log_paths:
        print(
            f"error: no such event log: {', '.join(missing) or DEFAULT_LOG_PATTERN}",
            file=sys.stderr,
        )
        return 1
    for pattern in missing:
        # Some logs were found, so this is a warning, not a failure: a typo or
        # a not-yet-shipped file must not cost the operator the other seven.
        print(f"warning: matched no event log: {pattern}", file=sys.stderr)

    analysis = analyze_files(
        log_paths, since=since, series_points=args.series_points,
    )

    if args.json:
        print(json.dumps(analysis.model_dump(), indent=2, default=str))
    else:
        print(format_report(analysis))
    return 0


def _is_loopback(host: str) -> bool:
    """Whether a bind address reaches only this machine.

    Used to decide whether to warn at startup: the API is unauthenticated, so
    every non-loopback bind is an operator decision that should be visible.
    Anything unparseable (a hostname, an empty string, `0.0.0.0`) counts as
    non-loopback — the warning is cheap and a missed exposure is not.
    """
    import ipaddress

    candidate = (host or "").strip().strip("[]")
    if candidate.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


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
    if not _is_loopback(config.server.host):
        # The API has no auth: chat, goal approve/reject and POST /config are
        # open to whoever can reach the port. Binding off-loopback is a
        # deliberate operator choice, so say so where it cannot be missed.
        print(f"WARNING: the API is UNAUTHENTICATED and bound to "
              f"{config.server.host} — anything that can reach "
              f"{config.server.host}:{config.server.port} can chat as the "
              f"operator, approve or reject goals, and change drive config. "
              f"Put it behind a tailscale ACL or an authenticating proxy "
              f"(docs/OPERATIONS.md §8).")
        logging.getLogger("prometheus.api").warning(
            "[server] API bound to %s:%d with no authentication — see "
            "docs/OPERATIONS.md §8",
            config.server.host, config.server.port,
        )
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
