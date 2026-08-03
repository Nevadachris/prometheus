"""Doing versus describing — one definition of what counts as execution.

Build Plan 2's finding F2: across 339 ticks the entity wrote 14 markdown
documents about tasks and executed zero programs, while narrating imminent
execution the whole time. The cause is not laziness — it is that
`write_file` on prose fed exactly the same drives as running the code would
have, and writing is easier, so it always won. Two subsystems then agreed
with the entity: the drive layer paid competence for a document, and the goal
layer's progress heuristic read the document's own words back as evidence
that the step it described was done.

This module is the single place that answers three questions both of those
subsystems now ask:

- Is this tool *doing* something (`is_execution_tool`) or *describing*
  something (`is_documentation_tool`)?
- Does this planned step ask for something to be RUN
  (`demands_execution`)?
- Did this action actually run an artifact the entity built
  (`ran_artifacts`)?

Nothing here nerfs writing. Documentation still satisfies expression, still
records progress, still produces artifacts. It just stops being paid as if it
were execution.
"""

from __future__ import annotations

import re
from typing import Any

# ── Tool classification ──────────────────────────────────────────────────────

EXECUTION_TOOLS: frozenset[str] = frozenset({"execute_code", "shell"})
"""Tools that make something happen outside the entity's own prose. These are
the tools whose success is evidence of competence: the code either ran or it
did not, and the result is not something the entity narrated."""

DOCUMENTATION_TOOLS: frozenset[str] = frozenset({"write_file", "journal"})
"""Tools whose entire output is text the entity wrote. Expression, not
competence — writing about a task is a real activity with a real drive behind
it, and it is not the task."""

DOCUMENTATION_PAYLOAD_PARAMS: dict[str, tuple[str, ...]] = {
    "write_file": ("content",),
    "journal": ("entry", "title"),
}
"""Which arguments of a documentation tool carry the prose the entity wrote.
Named per tool rather than guessed, so a payload cannot be confused with a
file path. `write_file`'s `path` is deliberately absent — a filename is a
label, not a claim about the world — while a journal's `title` is a sentence
the entity chose and belongs with its entry."""


def documentation_payload_params(tool_name: str | None) -> tuple[str, ...]:
    """Argument names carrying authored prose, for a documentation tool."""
    return DOCUMENTATION_PAYLOAD_PARAMS.get(tool_name or "", ())


def is_execution_tool(tool_name: str | None) -> bool:
    """Whether this tool runs something rather than describing something."""
    return bool(tool_name) and tool_name in EXECUTION_TOOLS


def is_documentation_tool(tool_name: str | None) -> bool:
    """Whether this tool's whole output is prose the entity authored."""
    return bool(tool_name) and tool_name in DOCUMENTATION_TOOLS


def documentation_payload(
    tool_name: str | None, tool_args: dict[str, Any] | None,
) -> str:
    """The prose a documentation action wrote, or "" for any other action."""
    parts = [
        str((tool_args or {}).get(param, "") or "")
        for param in documentation_payload_params(tool_name)
    ]
    return " ".join(p for p in parts if p)


# ── Does a planned step ask for execution? ───────────────────────────────────

_EXECUTION_MARKERS: frozenset[str] = frozenset({
    # Running something
    "run", "runs", "ran", "running", "rerun", "reruns", "execute", "executes",
    "executed", "executing", "execution", "invoke", "invokes", "invoking",
    "launch", "launches", "launching",
    # Verifying by running
    "test", "tests", "tested", "testing", "benchmark", "benchmarks",
    "benchmarked", "benchmarking", "profile", "profiles", "profiling",
    "debug", "debugs", "debugging",
    # Making something runnable happen
    "compile", "compiles", "compiling", "install", "installs", "installing",
    "deploy", "deploys", "deploying", "render", "renders", "rendering",
    "compute", "computes", "computing", "calculate", "calculates",
    "calculating", "simulate", "simulates", "simulating", "train", "trains",
    "training",
})
"""Words in a planned step that mean the step is not finished until something
has actually run.

Deliberately curated. Absent on purpose: "write", "document", "note",
"draft", "summarize", "plan", "design", "outline" — those steps genuinely ARE
done by writing, and a step asking for a document must stay closeable by
producing one. Absent for being too generic to mean anything: "start",
"generate", "create", "build", "make".

Known over-eagerness, accepted: "test", "benchmark" and "profile" are also
nouns, so "summarize the benchmark results" reads as execution-demanding.
That costs a step staying open one action longer than it had to, which is the
direction this family of heuristics has been biased toward since Build Plan 1
Phase 2 — a step wrongly left open costs staleness, a step wrongly closed
silently completes a goal that was never done."""

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z_'-]*")


def demands_execution(description: str, tool: str | None = None) -> bool:
    """Whether a planned step is only finished once something has RUN.

    Two independent signals, either sufficient: the step names an execution
    tool, or its description contains a word that means running. The tool
    signal is the stronger one — a step that says `tool="execute_code"` is
    unambiguous about what it wants — and the word signal covers the common
    case of an LLM-spawned step that carries a description and no tool.

    Args:
        description: The step's text.
        tool: The tool the step names, if any.

    Returns:
        True when documentation cannot honestly close this step.
    """
    if is_execution_tool(tool):
        return True
    words = {w.lower() for w in _WORD_RE.findall(description or "")}
    return bool(words & _EXECUTION_MARKERS)


# ── Artifacts that ran ───────────────────────────────────────────────────────

_SCRIPT_PATH_RE = re.compile(
    r"[\w~.][\w~./+-]*\."
    r"(?:py|pyw|ipynb|sh|bash|zsh|js|mjs|cjs|ts|rb|pl|lua|r|jl|go|c|cc|cpp|"
    r"rs|java|kt|sql|exe|bin)\b",
    re.IGNORECASE,
)
"""A path that looks like something you can run. Extensions only — a bare
`~/projects/thing` is a directory as far as this module can tell, and calling
it an artifact that ran would be a guess."""

_SEGMENT_SPLIT_RE = re.compile(r"[;&|\n]+")

_INTERPRETERS: frozenset[str] = frozenset({
    "python", "python3", "py", "pypy", "bash", "sh", "zsh", "dash", "node",
    "deno", "bun", "ruby", "perl", "lua", "rscript", "julia", "pytest",
    "make", "go", "cargo", "npm", "npx", "pnpm", "yarn", "uv", "poetry",
    "java", "javac", "gcc", "g++", "cc", "rustc", "time", "nohup", "exec",
    "source", "eval",
})
"""Command heads that mean the thing after them is being run, not read. `cat
script.py` and `ls -la script.py` are inspections, and crediting them as
execution would rebuild the exact confusion this module exists to end."""


def _shell_segment_invokes(segment: str) -> bool:
    """Whether a single shell command segment is running something."""
    tokens = segment.strip().lstrip("(").split()
    while tokens and tokens[0].lower() in ("sudo", "env", "nice", "time"):
        tokens = tokens[1:]
    if not tokens:
        return False
    head = tokens[0]
    if head.lower() in _INTERPRETERS:
        return True
    # `./script.sh`, `/opt/x/run.py`, `~/projects/x/main.py` — the path IS the
    # command.
    return head.startswith(("./", "/", "~/")) and bool(_SCRIPT_PATH_RE.match(head))


def ran_artifacts(
    tool_name: str | None,
    tool_args: dict[str, Any] | None,
) -> list[str]:
    """Runnable files this action actually ran, in order, deduplicated.

    This is the second half of "competence keys on execution": running an
    inline snippet is competence, and getting a file the entity itself built
    to run is the strongest evidence of it the architecture can observe from
    the outside.

    Only the arguments are read, never the output: a program that prints
    "wrote report.py" must not be able to credit itself with having run it.
    `shell` additionally requires an invocation — the file must be the command
    or follow an interpreter — because a shell that `cat`s a script has not
    run it. Code handed to `execute_code` is itself already running, so any
    runnable path named inside it counts; the surface is small (the entity has
    to have written the path into code that then executed successfully) and
    the alternative is parsing Python to find out whether `runpy`, `exec` or
    `subprocess` was the door.

    Args:
        tool_name: Tool that acted.
        tool_args: Its arguments.

    Returns:
        Paths that ran; empty for non-execution tools.
    """
    if not is_execution_tool(tool_name):
        return []

    args = tool_args or {}
    found: list[str] = []

    def collect(text: str) -> None:
        for match in _SCRIPT_PATH_RE.finditer(text or ""):
            path = match.group(0).rstrip(".")
            if path and path not in found:
                found.append(path)

    if tool_name == "execute_code":
        collect(str(args.get("code", "") or ""))
        return found

    command = str(args.get("command", "") or "")
    for segment in _SEGMENT_SPLIT_RE.split(command):
        if _shell_segment_invokes(segment):
            collect(segment)
    return found
