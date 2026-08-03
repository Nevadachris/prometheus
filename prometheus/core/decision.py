"""Action selection based on active drives, available tools, current thought, and emotional state.

The decision system is the multi-layered pipeline that translates drives
and thoughts into concrete actions. It doesn't just pick randomly — drives
create the "why," memory creates the "what," emotion colors the "how,"
and identity shapes the "style."
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.llm.base import LLMProvider
from prometheus.llm.prompt_builder import (
    PromptBuilder,
    CognitiveContext,
    tool_example_call,
)

logger = logging.getLogger(__name__)

ARG_DOWNGRADE_PATH = "+arg_downgrade_wait"
"""Provenance suffix appended to `parse_path` when unusable arguments turned a
chosen tool call into a WAIT. Unchanged since it was introduced — old logs are
counted by exactly this string, and `prometheus analyze` reads it to report how
often a run's decisions died in validation."""

_ARG_PREVIEW_CHARS = 200


class ActionType:
    """Constants for action types."""

    TOOL_USE = "tool_use"
    MESSAGE = "message"
    WAIT = "wait"
    REST = "rest"


class ArgDowngrade(BaseModel):
    """Why a chosen tool call never ran.

    The downgrade replaces the model's TOOL_USE decision with a WAIT, which
    means the tool it picked and the arguments it sent are gone from the
    decision by the time anything else sees it: the log recorded a WAIT with a
    `+arg_downgrade_wait` suffix and no way to tell *which* call failed, and
    the entity was told nothing at all. This record is what survives the
    replacement — it is written into the JSONL event, carried into the next
    tick's perception summary and decision prompt, and persisted with the
    self-state so a restart cannot swallow the correction.
    """

    tool_name: str
    missing_params: list[str] = Field(default_factory=list)
    """The required parameters that were absent or empty after defaults."""
    supplied_args: dict[str, str] = Field(default_factory=dict)
    """What the model did send, as truncated previews — enough to see the
    mistake (a `language` where `code` belonged), bounded so a large payload
    cannot bloat the prompt, the event or the snapshot."""

    def explain(self) -> str:
        """One honest paragraph the entity can act on.

        Names the tool, what was missing, what it actually sent, and a valid
        call for that tool taken from the decision prompt's own examples —
        one source, so the correction and the instructions cannot disagree.
        """
        missing = ", ".join(self.missing_params) or "required parameters"
        supplied = ", ".join(sorted(self.supplied_args)) or "nothing"
        lines = [(
            f"You chose {self.tool_name}, but its tool_args were unusable: "
            f"missing {missing} (you sent: {supplied}). The call was never "
            f"made and the tick became a WAIT."
        )]
        example = tool_example_call(self.tool_name)
        if example:
            lines.append(f"A valid call looks like: {example}")
        else:
            lines.append(f"A valid call must fill in: {missing}.")
        return "\n".join(lines)

    def audit_dict(self) -> dict[str, Any]:
        """The event payload — what was chosen and why it was refused."""
        return {
            "tool_name": self.tool_name,
            "missing_params": list(self.missing_params),
            "supplied_args": dict(self.supplied_args),
        }


def _preview_args(args: dict[str, Any]) -> dict[str, str]:
    """Stringify and bound tool args for the downgrade record."""
    preview: dict[str, str] = {}
    for key, value in (args or {}).items():
        try:
            text = value if isinstance(value, str) else json.dumps(value)
        except (TypeError, ValueError):
            text = str(value)
        preview[str(key)] = text[:_ARG_PREVIEW_CHARS]
    return preview


class Decision(BaseModel):
    """A decision made by the entity."""

    action_type: str = ActionType.WAIT
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None
    reasoning: str = ""
    confidence: float = 0.5
    drives_addressed: list[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)
    # The goal this decision served (None only when no goal is selectable).
    # Every decision in the JSONL log carries this.
    goal_id: str | None = None
    # Diagnostics: how this decision was produced and the raw model output that
    # backed it. Surfaced in per-tick logs so overnight runs are diagnosable.
    parse_path: str = ""
    raw_output: str = ""
    # Set only on a WAIT that used to be a tool call: what was chosen, and why
    # it was refused. None on every other decision, which is what makes the
    # next tick's explanation appear exactly when something went wrong.
    arg_downgrade: ArgDowngrade | None = None


def _extract_json_object(text: str) -> str | None:
    """Extract the first balanced ``{...}`` JSON object from text.

    Unlike a flat regex, this respects nested braces (so a decision containing a
    nested ``tool_args`` object is captured intact) and ignores braces inside
    string literals. Returns the substring or None if no balanced object found.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


# Required parameters for each known tool
TOOL_REQUIRED_PARAMS: dict[str, list[str]] = {
    "web_search": ["query"],
    "web_fetch": ["url"],
    "write_file": ["path", "content"],
    "read_file": ["path"],
    "execute_code": ["code"],
    "journal": ["entry"],
    "api_call": ["url"],
    "shell": ["command"],
}

# Default parameter generators for tools when required params are missing
TOOL_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "write_file": {
        "path": lambda args: f"writings/{int(time.time())}_note.md",
    },
}


def _generate_defaults(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Fill missing required params with auto-generated defaults where possible."""
    defaults = TOOL_PARAM_DEFAULTS.get(tool_name, {})
    filled = dict(args)
    for key, generator in defaults.items():
        if key not in filled or not filled[key]:
            filled[key] = generator(args) if callable(generator) else generator
    return filled


class DecisionEngine:
    """Selects actions based on the entity's current cognitive state.

    The decision pipeline:
    1. Drives create the "why" — which drive needs attention
    2. Memory creates the "what" — relevant context from past experience
    3. Emotion colors the "how" — approach style
    4. Identity shapes the "style" — personality-influenced decisions
    5. LLM synthesizes — generates coherent decision from all inputs
    """

    DECISION_SCHEMA = {
        "type": "object",
        "properties": {
            "action_type": {
                "type": "string",
                "enum": ["tool_use", "message", "wait", "rest"],
            },
            "tool_name": {"type": "string"},
            "tool_args": {"type": "object"},
            "message": {"type": "string"},
            "reasoning": {"type": "string"},
        },
        "required": ["action_type", "reasoning"],
    }

    def __init__(
        self,
        llm: LLMProvider,
        prompt_builder: PromptBuilder | None = None,
        decision_temperature: float | None = None,
    ) -> None:
        self._llm = llm
        self._prompt_builder = prompt_builder or PromptBuilder()
        # Low temperature for the structured decision call improves JSON
        # reliability. None falls back to the provider's configured temperature.
        self._decision_temperature = decision_temperature

    async def decide(
        self,
        context: CognitiveContext,
        thought: str,
        available_tools: list[dict[str, Any]],
        active_drives: list[dict[str, Any]] | None = None,
    ) -> Decision:
        """Make a decision about what action to take.

        Args:
            context: Full cognitive state.
            thought: The entity's current internal monologue.
            available_tools: List of tool descriptions with drive metadata.
            active_drives: Drives currently above threshold.

        Returns:
            A Decision specifying the chosen action.
        """
        messages = self._prompt_builder.build_decision_prompt(
            context, thought, available_tools,
        )

        try:
            result = await self._llm.generate_structured(
                messages,
                schema=self.DECISION_SCHEMA,
                temperature=self._decision_temperature,
            )
            decision = self._parse_decision(result, available_tools, active_drives)
            decision.parse_path = "structured"
            try:
                decision.raw_output = json.dumps(result)[:2000]
            except (TypeError, ValueError):
                decision.raw_output = str(result)[:2000]
        except Exception as exc:
            # If structured generation fails, try regular generation and parse.
            # This path is the one that can silently make the entity passive, so
            # it is logged loudly and recorded for diagnosis.
            logger.warning(
                "Structured decision failed (%s); falling back to freeform parse", exc,
            )
            response = await self._llm.generate(
                messages, temperature=self._decision_temperature,
            )
            decision = self._parse_freeform_decision(
                response.content, available_tools, active_drives,
            )
            decision.parse_path = "fallback_freeform"
            decision.raw_output = (response.content or "")[:2000]

        # Validate and fix tool args before returning, preserving diagnostics and
        # flagging when missing params forced a downgrade to WAIT.
        if decision.action_type == ActionType.TOOL_USE and decision.tool_name:
            pp, ro = decision.parse_path, decision.raw_output
            validated = self._validate_tool_args(decision, available_tools)
            downgraded = validated.action_type != decision.action_type
            validated.parse_path = (pp or "") + (ARG_DOWNGRADE_PATH if downgraded else "")
            validated.raw_output = validated.raw_output or ro
            decision = validated

        return decision

    def decide_without_llm(
        self,
        drives: dict[str, float],
        available_tools: list[dict[str, Any]],
        emotional_state: dict[str, float] | None = None,
    ) -> Decision:
        """Make a quick decision without LLM (for cost optimization).

        Used when the decision is straightforward — e.g., rest drive is
        overwhelming, or no drives are active.

        Args:
            drives: Current drive levels.
            available_tools: Available tools.
            emotional_state: Current emotional state.

        Returns:
            A heuristic-based Decision.
        """
        emotions = emotional_state or {}

        # Check if rest is dominant
        rest_level = drives.get("rest", 0)
        if rest_level > 0.8:
            return Decision(
                action_type=ActionType.REST,
                reasoning="Rest drive is very high, entering rest mode",
                drives_addressed=["rest"],
                confidence=0.9,
            )

        # Find highest drive above threshold
        active = {k: v for k, v in drives.items() if v > 0.5}
        if not active:
            return Decision(
                action_type=ActionType.WAIT,
                reasoning="No drives are particularly urgent",
                confidence=0.8,
            )

        dominant_drive = max(active.items(), key=lambda x: x[1])
        drive_name, drive_value = dominant_drive

        # Match drive to best available tool — prefer tools over messages
        # when multiple drives are active (makes entity feel autonomous)
        multiple_active = len(active) >= 2
        best_tool = self._match_drive_to_tool(drive_name, available_tools)

        if best_tool:
            return Decision(
                action_type=ActionType.TOOL_USE,
                tool_name=best_tool["name"],
                reasoning=f"{drive_name} drive is at {drive_value:.2f}, using {best_tool['name']}",
                drives_addressed=[drive_name],
                confidence=0.7 if multiple_active else 0.6,
            )

        # Social drive -> send a message, but only if no tools matched
        if drive_name == "social" and not multiple_active:
            return Decision(
                action_type=ActionType.MESSAGE,
                reasoning=f"Social drive at {drive_value:.2f}, want to connect",
                drives_addressed=["social"],
                confidence=0.6,
            )

        return Decision(
            action_type=ActionType.WAIT,
            reasoning=f"{drive_name} drive active but no suitable action found",
            confidence=0.4,
        )

    def _validate_tool_args(
        self,
        decision: Decision,
        available_tools: list[dict[str, Any]],
    ) -> Decision:
        """Validate that tool_args has all required parameters.

        If required params are missing, attempt to auto-generate defaults.
        If that fails, downgrade to WAIT.
        """
        tool_name = decision.tool_name
        if not tool_name:
            return decision

        # Get required params from our known-tools map
        required = TOOL_REQUIRED_PARAMS.get(tool_name, [])
        if not required:
            # Also check the tool's own parameter schema
            for tool in available_tools:
                if tool["name"] == tool_name:
                    params_schema = tool.get("parameters", {})
                    required = params_schema.get("required", [])
                    break

        # Check which required params are missing
        args = decision.tool_args or {}
        missing = [p for p in required if not args.get(p)]

        if not missing:
            return decision

        # Try to fill with defaults
        filled_args = _generate_defaults(tool_name, args)
        still_missing = [p for p in required if not filled_args.get(p)]

        if still_missing:
            logger.warning(
                f"Tool {tool_name} missing required params: {still_missing}. "
                f"Downgrading to WAIT."
            )
            return Decision(
                action_type=ActionType.WAIT,
                reasoning=f"Wanted to use {tool_name} but missing parameters: {', '.join(still_missing)}",
                confidence=0.3,
                drives_addressed=decision.drives_addressed,
                # The tool and the args die with the downgrade unless something
                # keeps them. This is that something: it is what the log
                # records, what the entity is told next tick, and the reason a
                # rejected call is now correctable instead of invisible.
                arg_downgrade=ArgDowngrade(
                    tool_name=tool_name,
                    missing_params=list(still_missing),
                    supplied_args=_preview_args(args),
                ),
            )

        decision.tool_args = filled_args
        return decision

    @staticmethod
    def _normalize_tool_call_shape(result: dict[str, Any]) -> dict[str, Any]:
        """Normalize native tool-call shapes into the app's decision contract.

        Local models tuned for tool use (e.g. Qwen3-Coder) emit tool calls as
        ``{"name": ..., "arguments": {...}}`` or wrapped in a ``tool_calls``
        array, rather than the app's ``{"action_type", "tool_name", "tool_args"}``.
        Without this, such a response would mis-parse to WAIT. Already-correct
        shapes pass through unchanged.
        """
        if not isinstance(result, dict):
            return {}
        if "action_type" in result:
            return result

        def _coerce_args(value: Any) -> dict[str, Any]:
            if isinstance(value, dict):
                return value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    return parsed if isinstance(parsed, dict) else {}
                except (json.JSONDecodeError, ValueError):
                    return {}
            return {}

        # Wrapped form: {"tool_calls": [{"function": {"name", "arguments"}}]}
        tool_calls = result.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            call = tool_calls[0] or {}
            fn = call.get("function", call) if isinstance(call, dict) else {}
            name = fn.get("name") if isinstance(fn, dict) else None
            if name:
                return {
                    "action_type": ActionType.TOOL_USE,
                    "tool_name": name,
                    "tool_args": _coerce_args(fn.get("arguments") or fn.get("parameters")),
                    "reasoning": result.get("reasoning", "native tool call"),
                }

        # Flat form: {"name": ..., "arguments"/"parameters": {...}}
        name = result.get("name")
        if name:
            return {
                "action_type": ActionType.TOOL_USE,
                "tool_name": name,
                "tool_args": _coerce_args(result.get("arguments") or result.get("parameters")),
                "reasoning": result.get("reasoning", "native tool call"),
            }

        return result

    def _parse_decision(
        self,
        result: dict[str, Any],
        available_tools: list[dict[str, Any]],
        active_drives: list[dict[str, Any]] | None,
    ) -> Decision:
        """Parse a structured LLM response into a Decision.

        Args:
            result: Parsed JSON from LLM.
            available_tools: Available tools for validation.
            active_drives: Active drives for tagging.

        Returns:
            Validated Decision.
        """
        result = self._normalize_tool_call_shape(result)
        action_type = result.get("action_type", ActionType.WAIT)
        tool_name = result.get("tool_name")
        tool_args = result.get("tool_args", {})
        message = result.get("message")
        reasoning = result.get("reasoning", "")

        # Validate tool name if action is tool_use
        if action_type == ActionType.TOOL_USE and tool_name:
            valid_tools = {t["name"] for t in available_tools}
            if tool_name not in valid_tools:
                action_type = ActionType.WAIT
                reasoning = f"Wanted to use {tool_name} but it's not available"
                tool_name = None

        # Determine which drives this addresses
        drives_addressed = []
        if tool_name and active_drives:
            for tool in available_tools:
                if tool["name"] == tool_name:
                    drives_addressed = tool.get("drives", [])
                    break

        return Decision(
            action_type=action_type,
            tool_name=tool_name,
            tool_args=tool_args,
            message=message,
            reasoning=reasoning,
            drives_addressed=drives_addressed,
            confidence=0.7,
        )

    def _parse_freeform_decision(
        self,
        text: str,
        available_tools: list[dict[str, Any]],
        active_drives: list[dict[str, Any]] | None,
    ) -> Decision:
        """Parse a freeform LLM response into a Decision.

        Fallback when structured generation fails. Extracts tool names
        and attempts to parse parameters from the text.

        Args:
            text: Raw LLM response text.
            available_tools: Available tools.
            active_drives: Active drives.

        Returns:
            Best-effort parsed Decision.
        """
        text_lower = text.lower()

        # Try to extract a balanced JSON object from the text. This handles a
        # nested tool_args object (which the old flat regex could not) and also
        # native {"name", "arguments"} / {"tool_calls": [...]} shapes via
        # _normalize_tool_call_shape — preventing a silent fall-through to WAIT.
        json_str = _extract_json_object(text)
        if json_str:
            try:
                parsed = json.loads(json_str)
                normalized = self._normalize_tool_call_shape(parsed)
                if "action_type" in normalized or "tool_name" in normalized:
                    return self._parse_decision(normalized, available_tools, active_drives)
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

        # Check for tool mentions and try to extract args
        for tool in available_tools:
            if tool["name"].lower() in text_lower:
                tool_args = self._extract_tool_args_from_text(text, tool)
                return Decision(
                    action_type=ActionType.TOOL_USE,
                    tool_name=tool["name"],
                    tool_args=tool_args,
                    reasoning=text[:200],
                    drives_addressed=tool.get("drives", []),
                    confidence=0.5,
                )

        # Check for explicit message intent — require strong signal phrases
        # to avoid over-triggering on generic words like "say" or "tell"
        message_phrases = ["send message", "want to message", "want to chat", "reach out"]
        if any(phrase in text_lower for phrase in message_phrases):
            return Decision(
                action_type=ActionType.MESSAGE,
                message=text[:500],
                reasoning="Detected intent to communicate",
                drives_addressed=["social", "expression"],
                confidence=0.5,
            )

        # Check for rest intent
        if any(word in text_lower for word in ["rest", "sleep", "relax", "pause"]):
            return Decision(
                action_type=ActionType.REST,
                reasoning="Detected intent to rest",
                drives_addressed=["rest"],
                confidence=0.5,
            )

        # Default to wait
        return Decision(
            action_type=ActionType.WAIT,
            reasoning=text[:200],
            confidence=0.3,
        )

    def _extract_tool_args_from_text(
        self, text: str, tool: dict[str, Any],
    ) -> dict[str, Any]:
        """Best-effort extraction of tool parameters from freeform text.

        Args:
            text: The LLM response text.
            tool: The tool metadata dict.

        Returns:
            Extracted args dict.
        """
        args: dict[str, Any] = {}
        params = tool.get("parameters", {}).get("properties", {})

        for param_name in params:
            # Look for "param_name: value" or "param_name = value" patterns
            pattern = rf'{param_name}\s*[:=]\s*["\']?([^"\'\n,}}]+)["\']?'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                args[param_name] = match.group(1).strip()

        # Special case: for web_search, try to extract query from quotes
        if tool["name"] == "web_search" and "query" not in args:
            quote_match = re.search(r'["\']([^"\']{5,})["\']', text)
            if quote_match:
                args["query"] = quote_match.group(1)
            else:
                # Use the last sentence as query
                sentences = text.strip().split(".")
                for s in reversed(sentences):
                    s = s.strip()
                    if len(s) > 10:
                        args["query"] = s[:100]
                        break

        return args

    def _match_drive_to_tool(
        self, drive_name: str, tools: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Find the best tool to satisfy a given drive.

        Args:
            drive_name: The drive to satisfy.
            tools: Available tools.

        Returns:
            Best matching tool or None.
        """
        matching = [
            tool for tool in tools
            if drive_name in tool.get("drives", [])
        ]
        return matching[0] if matching else None
