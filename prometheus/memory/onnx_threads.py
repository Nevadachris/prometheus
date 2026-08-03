"""Stop onnxruntime from writing an affinity plan into the container's stderr.

Episodic memory is ChromaDB, and ChromaDB's default embedding function runs
`all-MiniLM-L6-v2` under onnxruntime. Left to its defaults, ORT sizes the
intra-op thread pool from the visible CPU count and then pins each worker to a
core. Inside an LXC whose cpuset does not match what it counted, every one of
those pins fails, and ORT says so on stderr — per thread, per session, at a
severity ChromaDB's own `log_severity_level = 3` does not cover, because the
message is written through ORT's *default* logger rather than the session's:

    [E:onnxruntime:, env.cc:… ThreadMain] pthread_setaffinity_np failed for
    thread: 1234, index: 0, mask: {…}, error code: 22 error msg: Invalid
    argument. Specify the number of threads explicitly so the affinity is not
    set.

The last sentence is ORT's own advice and the fix implemented here: when
`intra_op_num_threads` is set explicitly, ORT builds no affinity plan
(`auto_set_affinity: 0`) and the calls that were failing never happen. Raising
the default logger's severity instead would only hide the complaint — and would
have to hide genuine ORT errors with it, since the failure is logged at ERROR.

Reaching that setting is the awkward part. ChromaDB constructs its
`SessionOptions` inside a `cached_property`, hands it to `InferenceSession` and
exposes no hook, so the only ways in are to reimplement that property in a
subclass — which would fossilize today's ChromaDB internals in this repo and
drift the first time upstream changes them — or to change what
`onnxruntime.SessionOptions()` returns before the session is built. This module
does the latter: `SessionOptions` is replaced with a subclass that presets the
thread count in `__init__` and is otherwise the same class. Anything that wants
a different value still gets it, because assigning the attribute afterwards
wins — this sets a default, it does not override a decision. ChromaDB's own
`log_severity_level` and `graph_optimization_level` are applied on top of ours,
untouched.

The seam is narrow but it is somebody else's module, so it is loud: one
greppable INFO line, a provenance string naming which path was taken, a config
knob (`memory.onnx_intra_op_threads`, 0 to leave ORT alone), and a test that
drives the real ChromaDB embedding function and fails if the seam ever moves.
It never raises: a missing or unexpected onnxruntime costs the operator some
stderr noise, and `docs/OPERATIONS.md` §11 documents the container-side
workaround for exactly that case.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Set on the subclass so a second call can recognize its own work without
# module-level state — the truth is whatever is installed on onnxruntime.
_MARKER = "_prometheus_intra_op_threads"
_ORIGINAL = "_prometheus_original_session_options"

# Provenance values, this mechanism's `parse_path`. Reported on the INFO line
# and returned to the caller.
CONFIGURED = "configured"
ALREADY_CONFIGURED = "already_configured"
DISABLED = "disabled"
RUNTIME_MISSING = "onnxruntime_missing"
UNSUPPORTED = "unsupported"
RESTORED = "restored"
NOT_CONFIGURED = "not_configured"


def configure_onnx_threads(intra_op_threads: int = 1) -> str:
    """Make onnxruntime sessions default to an explicit thread count.

    Call once, before anything creates an ONNX session — in this process that
    means before the first ChromaDB embedding, so `PrometheusApp._startup`
    calls it ahead of building the memory stores.

    Args:
        intra_op_threads: Threads per session for intra-op parallelism. 1 is
            plenty for a 22M-parameter sentence embedder and leaves the LXC's
            cores to the rest of the entity. 0 or less disables the mechanism
            and restores onnxruntime's own default (which is what produces the
            affinity spam in a container).

    Returns:
        A provenance string: `configured`, `already_configured`, `disabled`,
        `onnxruntime_missing` or `unsupported`. Never raises.
    """
    if intra_op_threads <= 0:
        logger.info(
            "[onnx] thread count left to onnxruntime (memory."
            "onnx_intra_op_threads=%d) — expect affinity warnings in a "
            "container; see docs/OPERATIONS.md §11",
            intra_op_threads,
        )
        return DISABLED

    try:
        # Imported late and locally: this must run before the first session
        # is built, and importing ORT at module scope would drag it into
        # every process that imports the memory package.
        import onnxruntime
    except Exception:  # noqa: BLE001 — a missing runtime is not this repo's problem
        logger.info("[onnx] onnxruntime not importable; thread count not set")
        return RUNTIME_MISSING

    installed = getattr(onnxruntime.SessionOptions, _MARKER, None)
    if installed is not None:
        logger.info(
            "[onnx] session thread count already set to %d (path=%s)",
            installed, ALREADY_CONFIGURED,
        )
        return ALREADY_CONFIGURED

    base = onnxruntime.SessionOptions
    try:
        class _PrometheusSessionOptions(base):  # type: ignore[misc, valid-type]
            """`SessionOptions` with the intra-op thread count already set.

            Identical to the class it replaces in every other respect; the
            preset is applied in `__init__`, so a caller that assigns
            `intra_op_num_threads` itself still wins.
            """

            def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
                super().__init__(*args, **kwargs)
                self.intra_op_num_threads = intra_op_threads

        setattr(_PrometheusSessionOptions, _MARKER, intra_op_threads)
        setattr(_PrometheusSessionOptions, _ORIGINAL, base)
        # Prove it works on this build before installing it: a SessionOptions
        # that cannot be subclassed or whose attribute is read-only must not
        # be allowed to break every embedding in the process.
        probe = _PrometheusSessionOptions()
        if probe.intra_op_num_threads != intra_op_threads:
            raise RuntimeError(
                "intra_op_num_threads did not take: "
                f"{probe.intra_op_num_threads} != {intra_op_threads}"
            )
        onnxruntime.SessionOptions = _PrometheusSessionOptions
    except Exception:  # degrade to noisy stderr, never to a crash
        logger.warning(
            "[onnx] could not preset the session thread count on this "
            "onnxruntime build; affinity warnings may appear in a container "
            "(docs/OPERATIONS.md §11)",
            exc_info=True,
        )
        return UNSUPPORTED

    logger.info(
        "[onnx] onnx sessions will use intra_op_num_threads=%d (path=%s) — "
        "no affinity plan, so no per-thread stderr warnings in a container",
        intra_op_threads, CONFIGURED,
    )
    return CONFIGURED


def restore_onnx_threads() -> str:
    """Put onnxruntime's own `SessionOptions` back.

    The patch above is process-global, which is the kind of thing that should
    be reversible: a caller embedding this package (or a test that has to see
    onnxruntime as it ships) can undo it. Sessions already built keep the
    thread count they were built with — a session's options are read once.

    Returns:
        `restored`, `not_configured`, or `onnxruntime_missing`. Never raises.
    """
    try:
        import onnxruntime
    except Exception:  # noqa: BLE001 — a missing runtime is not an error here
        return RUNTIME_MISSING

    original = getattr(onnxruntime.SessionOptions, _ORIGINAL, None)
    if original is None:
        return NOT_CONFIGURED
    onnxruntime.SessionOptions = original
    logger.info("[onnx] restored onnxruntime's own SessionOptions (path=%s)", RESTORED)
    return RESTORED
