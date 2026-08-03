"""The directive channel — what the operator says becomes what the entity wants.

Before this module, a user could talk to the entity but could not direct it.
Chat messages reached `generate_chat_response`, the entity replied "I'm ready
to execute the code now", and the next tick returned to its own self-spawned
goal: nothing routed user intent into the goal store, so an instruction had
exactly the lifetime of one reply (run-001/002/003, finding F1).

This module answers one question honestly: **is this message an instruction, or
is it conversation?** It answers it the way every other consequential judgment
in this codebase is made — LLM structured output first, a conservative
heuristic second, and the path that produced the answer recorded forever in
`detection_path` (the directive-layer analogue of a decision's `parse_path`).

What it deliberately does NOT do is create goals. Turning an accepted directive
into a `Goal` — motivation, review mode, the duplicate guard, persistence and
the audit event — belongs to `GoalSystem.spawn_directive_goal`, so that there
stays exactly one place in this codebase that decides whether a goal comes into
existence.

The heuristic is biased toward false negatives on purpose. Missing a directive
costs one reply the operator can repeat; inventing one fills the goal store
with objects nobody asked for, and "how are you feeling?" must never become
something the entity pursues for the next hour.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterable

from pydantic import BaseModel, Field

from prometheus.config import DirectivesConfig
from prometheus.core.goals import NextAction
from prometheus.llm.base import LLMProvider, Message, MessageRole

logger = logging.getLogger(__name__)


# ── Detection paths (this layer's `parse_path`) ──────────────────────────────

PATH_LLM = "llm_structured"
PATH_HEURISTIC = "heuristic_fallback"
PATH_DISABLED = "disabled"


# ── Heuristic vocabulary ─────────────────────────────────────────────────────

# Verbs that, used imperatively, name work rather than talk. `tell`, `say`,
# `explain` and `describe` are deliberately absent: "tell me about your
# projects" is a request for conversation, and the entity already answers those.
_ACTION_VERBS: frozenset[str] = frozenset({
    "add", "analyse", "analyze", "benchmark", "build", "calculate", "chart",
    "check", "clean", "code", "compare", "compile", "compute", "configure",
    "copy", "count", "create", "debug", "delete", "deploy", "diagnose",
    "document", "download", "draft", "edit", "execute", "extract", "fetch",
    "find", "fix", "generate", "graph", "implement", "improve", "insert",
    "inspect", "install", "investigate", "launch", "list", "log", "look",
    "make", "measure", "modify", "move", "open", "organise", "organize",
    "parse", "plot", "post", "profile", "publish", "read", "refactor",
    "remove", "rename", "render", "research", "restart", "review", "run",
    "save", "script", "search", "set", "setup", "simulate", "solve", "sort",
    "start", "stop", "store", "study", "summarise", "summarize", "test",
    "train", "try", "update", "upgrade", "verify", "visualise", "visualize",
    "write",
})

# Framings that turn a sentence into a request. Matched against the opening of
# the message, so "I was wondering what you would build" is not a directive
# just because it contains "would you".
_REQUEST_FRAMINGS: tuple[str, ...] = (
    "can you", "could you", "would you", "will you", "please",
    "i want you to", "i'd like you to", "i would like you to",
    "i need you to", "i'd like you", "your task is", "your job is",
    "go ahead and", "make sure you", "you should", "you need to",
    "let's", "lets ", "how about you", "why don't you", "why dont you",
)

# How far into the message a request framing still counts as the framing.
_FRAMING_WINDOW_CHARS = 60

# Concrete nouns that make an instruction actionable rather than rhetorical.
_ARTIFACT_WORDS: frozenset[str] = frozenset({
    "script", "file", "code", "program", "command", "directory", "folder",
    "project", "function", "module", "repo", "repository", "test", "tests",
    "notebook", "report", "page", "url", "endpoint", "dataset", "csv",
    "json", "python", "shell", "output", "log", "logs",
})

# Leading verb -> the tool that verb usually means. Only applied when the tool
# is actually registered, so a hint can never name a tool that does not exist.
_VERB_TOOL_HINTS: dict[str, str] = {
    "write": "write_file", "draft": "write_file", "document": "write_file",
    "save": "write_file", "create": "write_file", "generate": "write_file",
    "run": "execute_code", "execute": "execute_code", "compute": "execute_code",
    "calculate": "execute_code", "plot": "execute_code", "chart": "execute_code",
    "simulate": "execute_code", "benchmark": "execute_code", "test": "execute_code",
    "search": "web_search", "find": "web_search", "look": "web_search",
    "research": "web_search", "investigate": "web_search", "study": "web_search",
    "fetch": "web_fetch", "download": "web_fetch", "open": "web_fetch",
    "read": "read_file",
    "install": "shell", "check": "shell", "list": "shell", "inspect": "shell",
    "start": "shell", "restart": "shell", "configure": "shell", "setup": "shell",
}

# Clause separators for splitting one instruction into ordered steps.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<=[.!?;\n])\s+|\s+and then\s+|\s*,?\s+then\s+)", re.IGNORECASE,
)

# Connectives left at the head of a clause once it has been split off. They
# carry no instruction, and leaving them there would hide the step's leading
# imperative verb from the tool-hint lookup.
_LEADING_CONNECTIVE_RE = re.compile(
    r"^(?:and then|and also|and|then|next|after that|afterwards|also|finally)\b[\s,:-]*",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z'-]*")


class DirectiveAction(BaseModel):
    """One step derived from the directive text."""

    description: str
    tool: str | None = None


class DirectiveAssessment(BaseModel):
    """The verdict on one user message, with the evidence behind it.

    `accepted` is the single rule both tiers are judged by: the classifier said
    directive AND was confident enough. Everything else on this model is what a
    later reader (or `prometheus analyze`) needs to understand why.
    """

    is_directive: bool = False
    confidence: float = 0.0
    detection_path: str = PATH_HEURISTIC
    """How the verdict was reached — `llm_structured` / `heuristic_fallback` /
    `disabled`. The directive layer's analogue of a decision's `parse_path`."""

    reasoning: str = ""
    message: str = ""
    title: str = ""
    description: str = ""
    next_actions: list[DirectiveAction] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    drives_served: dict[str, float] = Field(default_factory=dict)
    llm_error: str = ""
    """Why the LLM tier was not used, when it was not. Empty otherwise."""

    def accepted(self, min_confidence: float) -> bool:
        """Whether this message should become a goal."""
        return bool(self.is_directive) and self.confidence >= min_confidence

    def goal_actions(self) -> list[NextAction]:
        """The assessment's steps as goal `next_actions`."""
        return [
            NextAction(description=a.description, tool=a.tool)
            for a in self.next_actions
        ]

    def audit_dict(self) -> dict[str, Any]:
        """Compact provenance for events and goal payloads."""
        return {
            "is_directive": self.is_directive,
            "confidence": round(self.confidence, 4),
            "detection_path": self.detection_path,
            "reasoning": self.reasoning[:300],
            "message": self.message[:500],
            "llm_error": self.llm_error[:200],
        }


# The LLM tier's contract. `is_directive` is the discriminating field: a
# provider (or a test double) that answers a different schema's payload is
# rejected by `_assessment_from_payload` and the heuristic answers instead.
DIRECTIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_directive": {"type": "boolean"},
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
        "goal": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "description": {"type": "string"},
                "next_actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "tool": {"type": "string"},
                        },
                        "required": ["description"],
                    },
                },
                "completion_criteria": {
                    "type": "array", "items": {"type": "string"},
                },
                "drives_served": {"type": "object"},
            },
        },
    },
    "required": ["is_directive", "confidence"],
}


# ── Heuristics (module-level so they are independently testable) ─────────────


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def strip_request_framing(text: str) -> str:
    """Remove a leading politeness/request framing from an instruction.

    "Can you please write a fibonacci script" -> "write a fibonacci script",
    so the goal's title reads as the work rather than as the asking.
    """
    cleaned = text.strip()
    changed = True
    while changed:
        changed = False
        lowered = cleaned.lower()
        for framing in _REQUEST_FRAMINGS:
            if lowered.startswith(framing):
                cleaned = cleaned[len(framing):].lstrip(" ,:-")
                changed = True
                break
        for filler in ("please ", "just ", "also ", "now ", "then "):
            if cleaned.lower().startswith(filler):
                cleaned = cleaned[len(filler):].lstrip(" ,:-")
                changed = True
    return cleaned.strip()


def leading_action_verb(text: str) -> str | None:
    """The imperative verb a clause opens with, if it opens with one."""
    words = _words(strip_request_framing(text))
    if not words:
        return None
    if words[0] in _ACTION_VERBS:
        return words[0]
    # "go and write ...", "go write ..." — one hop past a movement verb.
    if words[0] in ("go", "please") and len(words) > 1 and words[1] in _ACTION_VERBS:
        return words[1]
    if words[0] == "go" and len(words) > 2 and words[1] == "and" and words[2] in _ACTION_VERBS:
        return words[2]
    return None


def _request_framing(text: str) -> str | None:
    """The request framing this message opens with, if any."""
    lowered = text.strip().lower()[:_FRAMING_WINDOW_CHARS]
    for framing in _REQUEST_FRAMINGS:
        if framing in lowered:
            return framing.strip()
    return None


def split_into_steps(text: str, limit: int = 4) -> list[str]:
    """Split an instruction into its ordered steps, order preserved.

    Leading connectives are stripped from each clause, so "…, then run it"
    becomes the step "run it" — which is what makes the step's own imperative
    verb visible to `infer_tool`.
    """
    parts = [
        _LEADING_CONNECTIVE_RE.sub("", p.strip(" ,;.-")).strip(" ,;.-")
        for p in _CLAUSE_SPLIT_RE.split(text)
    ]
    steps = [p for p in parts if len(_words(p)) >= 2]
    if not steps:
        cleaned = text.strip()
        return [cleaned] if cleaned else []
    return steps[:limit]


def infer_tool(step: str, available_tools: Iterable[str] = ()) -> str | None:
    """The tool a step's leading verb names, when that tool is registered."""
    available = set(available_tools)
    if not available:
        return None
    verb = leading_action_verb(step)
    if verb is None:
        return None
    tool = _VERB_TOOL_HINTS.get(verb)
    return tool if tool in available else None


def heuristic_assess(
    message: str, available_tools: Iterable[str] = (), max_actions: int = 4,
) -> DirectiveAssessment:
    """Classify a message without an LLM, and derive a goal from it if it is one.

    Two shapes count as an instruction, and nothing else does:

    1. the message opens with an imperative action verb ("write a script that…"),
    2. it opens with a request framing and contains an action verb
       ("could you run the benchmark and save the numbers").

    Everything else — questions about the entity's state, observations,
    "tell me about X" — is conversation. That rule is deliberately narrow: this
    tier exists to keep the channel working when the model is unavailable, not
    to be clever, and a false positive costs the goal store while a false
    negative costs one repeated sentence.
    """
    text = (message or "").strip()
    if not text:
        return DirectiveAssessment(
            detection_path=PATH_HEURISTIC, reasoning="empty message",
        )

    framing = _request_framing(text)
    verb = leading_action_verb(text)
    body = strip_request_framing(text)
    contains_action_verb = any(w in _ACTION_VERBS for w in _words(body))

    if verb is not None:
        confidence = 0.75
        why = f"opens with the imperative verb '{verb}'"
    elif framing is not None and contains_action_verb:
        confidence = 0.7
        why = f"request framing '{framing}' followed by an action verb"
    else:
        return DirectiveAssessment(
            is_directive=False,
            confidence=0.0,
            detection_path=PATH_HEURISTIC,
            message=text,
            reasoning=(
                "no leading imperative and no request framing with an action "
                "verb — read as conversation"
            ),
        )

    if framing is not None and verb is not None:
        confidence += 0.05
        why += f", after the request framing '{framing}'"
    if any(w in _ARTIFACT_WORDS for w in _words(body)):
        confidence += 0.05
        why += "; names a concrete artifact"
    confidence = min(0.95, confidence)

    steps = split_into_steps(body, limit=max_actions)
    actions = [
        DirectiveAction(description=step, tool=infer_tool(step, available_tools))
        for step in steps
    ]
    first_sentence = re.split(r"(?<=[.!?])\s+", body)[0].strip()
    title = (first_sentence or body)[:100].strip(" .")

    return DirectiveAssessment(
        is_directive=True,
        confidence=confidence,
        detection_path=PATH_HEURISTIC,
        message=text,
        reasoning=why,
        title=title,
        description=body,
        next_actions=actions,
        # The instruction itself is the completion criterion: the goal is done
        # when what the operator asked for has happened. Criteria are carried as
        # the goal's open_questions, which is the mechanism that already decides
        # completion — see docs/DECISIONS.md.
        completion_criteria=[body[:300]] if body else [],
    )


# ── Detector (two tiers, provenance on every verdict) ────────────────────────


class DirectiveDetector:
    """Decides whether a user message is an instruction.

    Tier 1 is the LLM against `DIRECTIVE_SCHEMA`; tier 2 is `heuristic_assess`.
    The heuristic answers whenever the model is absent, raises, or returns a
    payload that does not actually answer the question — the same two-tier
    defense the decision engine and goal spawning use, for the same reason: a
    silent classification failure would put the channel back where F1 found it.
    """

    def __init__(
        self,
        config: DirectivesConfig,
        llm: LLMProvider | None = None,
    ) -> None:
        self._config = config
        self._llm = llm

    @property
    def config(self) -> DirectivesConfig:
        """The directive-channel configuration in force."""
        return self._config

    async def assess(
        self,
        message: str,
        available_tools: Iterable[str] = (),
    ) -> DirectiveAssessment:
        """Classify one message and, if it is a directive, derive a goal from it.

        Args:
            message: What the user said.
            available_tools: Registered tool names, so derived next_actions can
                only ever name a tool that exists.

        Returns:
            The assessment, always — this never raises, because a classifier
            failure must not be able to take a tick down.
        """
        text = (message or "").strip()[: self._config.max_message_chars]
        if not self._config.enabled:
            return DirectiveAssessment(
                detection_path=PATH_DISABLED,
                message=text,
                reasoning="directive channel disabled by config",
            )
        if not text:
            return DirectiveAssessment(
                detection_path=PATH_HEURISTIC, reasoning="empty message",
            )

        tools = sorted(set(available_tools))
        llm_error = ""
        if self._llm is not None:
            try:
                payload = await self._llm.generate_structured(
                    self._build_messages(text, tools), schema=DIRECTIVE_SCHEMA,
                )
                assessment = self._assessment_from_payload(payload, text, tools)
                if assessment is not None:
                    return assessment
                llm_error = "unusable payload (no boolean is_directive)"
                logger.warning(
                    "[directive] classification returned an unusable payload; "
                    "falling back to the heuristic",
                )
            except Exception as exc:  # noqa: BLE001 — tier 2 is the answer
                llm_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "[directive] classification failed (%s); falling back to "
                    "the heuristic", exc,
                )

        assessment = heuristic_assess(
            text, available_tools=tools, max_actions=self._config.max_next_actions,
        )
        assessment.llm_error = llm_error
        return assessment

    # ── LLM tier ──────────────────────────────────────────────────────────

    def _build_messages(self, message: str, tools: list[str]) -> list[Message]:
        """Build the classification prompt."""
        tool_line = ", ".join(tools) if tools else "none"
        system = (
            "You classify messages sent to an autonomous digital entity. "
            "Exactly one question matters: is this message an INSTRUCTION the "
            "entity is being asked to carry out, or is it CONVERSATION? "
            "Conversation includes questions about how it feels, what it "
            "thinks, what it is working on, and any request for an answer "
            "rather than for work. An instruction asks it to DO something with "
            "its tools — write, run, build, fetch, check, fix. When a message "
            "is genuinely both, treat it as an instruction only if real work is "
            "being asked for."
        )
        user = (
            f"Message from the user:\n{message}\n\n"
            f"Tools the entity has: {tool_line}\n\n"
            "Respond with JSON only, in this exact shape:\n"
            '{"is_directive": true, "confidence": 0.0-1.0, '
            '"reasoning": "one sentence", '
            '"goal": {"title": "short name for the work", '
            '"description": "what was asked, in the user\'s terms", '
            '"next_actions": [{"description": "concrete first step", '
            '"tool": "tool_name"}], '
            '"completion_criteria": ["what must be true for this to be done"], '
            '"drives_served": {"competence": 0.8}}}\n\n'
            "Rules:\n"
            "- omit \"goal\" entirely when is_directive is false\n"
            "- title under 12 words; it names the WORK, not the asking\n"
            "- 1-4 next_actions, most important first, in the order to do them\n"
            "- next_actions may only name tools from the list above\n"
            "- 1-3 completion_criteria, each checkable from a tool's output\n"
            "- confidence is how sure you are that this is an instruction\n"
        )
        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user),
        ]

    def _assessment_from_payload(
        self, payload: Any, message: str, tools: list[str],
    ) -> DirectiveAssessment | None:
        """Validate a structured verdict, or None when it does not answer.

        `is_directive` must be a real boolean. Anything else — a missing field,
        a string, another schema's payload — means the model did not answer this
        question, and guessing from a payload that was never about directives is
        exactly how a channel starts inventing goals.
        """
        if not isinstance(payload, dict):
            return None
        verdict = payload.get("is_directive")
        if not isinstance(verdict, bool):
            return None

        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        reasoning = str(payload.get("reasoning") or "").strip()[:500]

        if not verdict:
            return DirectiveAssessment(
                is_directive=False,
                confidence=confidence,
                detection_path=PATH_LLM,
                message=message,
                reasoning=reasoning or "classified as conversation",
            )

        goal = payload.get("goal")
        goal = goal if isinstance(goal, dict) else {}
        body = strip_request_framing(message)

        title = str(goal.get("title") or "").strip()[:120]
        if not title:
            title = (re.split(r"(?<=[.!?])\s+", body)[0] or body)[:100].strip(" .")
        description = str(goal.get("description") or "").strip()[:1000] or body

        actions: list[DirectiveAction] = []
        raw_actions = goal.get("next_actions")
        if isinstance(raw_actions, list):
            for raw in raw_actions[: self._config.max_next_actions]:
                if isinstance(raw, str) and raw.strip():
                    actions.append(DirectiveAction(description=raw.strip()[:300]))
                elif isinstance(raw, dict):
                    desc = str(raw.get("description") or "").strip()[:300]
                    if not desc:
                        continue
                    tool = raw.get("tool")
                    tool = str(tool) if tool and str(tool) in tools else None
                    actions.append(DirectiveAction(description=desc, tool=tool))
        if not actions:
            # A directive with no steps is a directive nobody can act on, so the
            # text is split the way the heuristic tier would split it. The
            # verdict stays the model's; only the derivation falls back.
            actions = [
                DirectiveAction(description=step, tool=infer_tool(step, tools))
                for step in split_into_steps(body, limit=self._config.max_next_actions)
            ]

        criteria: list[str] = []
        raw_criteria = goal.get("completion_criteria")
        if isinstance(raw_criteria, list):
            criteria = [
                str(c).strip()[:300] for c in raw_criteria if str(c).strip()
            ][: self._config.max_completion_criteria]
        if not criteria and body:
            criteria = [body[:300]]

        drives: dict[str, float] = {}
        raw_drives = goal.get("drives_served")
        if isinstance(raw_drives, dict):
            for name, weight in raw_drives.items():
                try:
                    value = max(0.0, min(1.0, float(weight)))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    drives[str(name)] = value

        return DirectiveAssessment(
            is_directive=True,
            confidence=confidence,
            detection_path=PATH_LLM,
            message=message,
            reasoning=reasoning or "classified as an instruction",
            title=title,
            description=description,
            next_actions=actions,
            completion_criteria=criteria,
            drives_served=drives,
        )
