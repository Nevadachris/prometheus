"""Outbound-request auditing — every request a tool makes is logged first.

The entity's reach beyond its LXC is exactly the set of URLs its tools call,
so that set is what containment has to be able to review. Every network tool
calls `audit_net_request` immediately before it opens a connection, which
emits a `net_request` JSONL event with the full URL plus a greppable `[net]`
INFO line.

Before, not after, on purpose: a request that hangs, that crashes the process,
or that the host firewall drops is precisely the request an operator needs to
see, and an audit written on the way back records only the requests that
behaved.

The audit never raises and never blocks a request. It is a witness, not a
gate — the gates are the host firewall and the Tailscale ACL described in
`docs/OPERATIONS.md`.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class NetRequestSink(Protocol):
    """The slice of `EventLogger` a network tool needs.

    Typed as a protocol so tools depend on the one method they call rather
    than on the whole event subsystem, and so tests can pass a recorder.
    """

    async def log_net_request(
        self,
        tool: str,
        url: str,
        method: str = "GET",
        data: dict[str, Any] | None = None,
    ) -> None:
        ...


async def audit_net_request(
    sink: NetRequestSink | None,
    *,
    tool: str,
    url: str,
    method: str = "GET",
    **extra: Any,
) -> None:
    """Record an outbound request before it is made. Never raises.

    Args:
        sink: The event logger, or None — a tool built without one still
            writes the `[net]` INFO line, so the process log keeps the audit
            even where the JSONL sink is missing.
        tool: The tool about to make the request.
        url: The full URL, unredacted.
        method: HTTP method.
        **extra: Extra context recorded on the event (search provider, why).
    """
    logger.info(
        "[net] net_request tool=%s method=%s url=%s%s",
        tool, method, url,
        "".join(f" {key}={value}" for key, value in sorted(extra.items())),
    )
    if sink is None:
        return
    try:
        await sink.log_net_request(
            tool=tool, url=url, method=method, data=dict(extra) or None,
        )
    except Exception:  # noqa: BLE001 — auditing must not break the entity's tools
        logger.exception("[net] failed to record net_request for %s", url)
