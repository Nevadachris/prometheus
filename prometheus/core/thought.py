"""Internal monologue generation using LLM with full cognitive state injection.

Every consciousness tick that requires higher reasoning produces an internal
monologue — the entity's "stream of consciousness." This is what makes it
feel alive in the UI.
"""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field

from prometheus.llm.base import LLMProvider, LLMResponse
from prometheus.llm.prompt_builder import PromptBuilder, CognitiveContext

# Pattern to match XML-like tool call blocks in chat responses
_TOOL_CALL_PATTERN = re.compile(
    r"<(?:tool_use|tool_call|function_call|tool_name|name)[^>]*>.*?</(?:tool_use|tool_call|function_call|tool_name|name)>",
    re.DOTALL | re.IGNORECASE,
)
# Pattern to match self-closing or unclosed tool tags
_TOOL_TAG_PATTERN = re.compile(
    r"</?(?:tool_use|tool_call|function_call|tool_name|tool_params|name|parameter|command|query)[^>]*>",
    re.IGNORECASE,
)
# Pattern to match bare JSON tool invocations like {"name": "shell", "arguments": {...}}
_JSON_TOOL_PATTERN = re.compile(
    r'\{\s*"name"\s*:\s*"(?:shell|web_search|web_fetch|execute_code|write_file|read_file|journal)"'
    r'[^}]*(?:\{[^}]*\}[^}]*)?\}',
    re.DOTALL,
)
# Tool names the entity might try to invoke via text
_TOOL_INTENT_NAMES = {"shell", "web_search", "web_fetch", "execute_code", "write_file", "read_file", "journal"}
# Argument keys that, alongside a tool name, mark a blob as a tool call
_TOOL_ARG_KEYS = ('"arguments"', '"parameters"', '"command"', '"query"', '"code"', '"url"', '"path"', '"entry"')


def _balanced_object(text: str, start: int) -> str | None:
    """Return the balanced ``{...}`` substring beginning at index ``start``."""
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


def _looks_like_tool_json(blob: str) -> str | None:
    """If a JSON blob looks like a tool call, return the tool name, else None."""
    lowered = blob.lower()
    has_arg_key = any(k in lowered for k in _TOOL_ARG_KEYS)
    # Native {"name": "<tool>", "arguments": {...}} shape
    if '"name"' in lowered and has_arg_key:
        m = re.search(r'"name"\s*:\s*"([a-zA-Z_]+)"', blob)
        if m:
            return m.group(1)
        return "tool"
    # A blob that names a known tool and carries argument-like keys
    if has_arg_key:
        for tool_name in _TOOL_INTENT_NAMES:
            if f'"{tool_name}"' in lowered:
                return tool_name
    return None


def _strip_balanced_tool_json(text: str) -> tuple[str, str | None]:
    """Remove balanced JSON objects that look like tool calls; detect tool name.

    Handles nested ``arguments`` objects (which a flat regex cannot), covering the
    native tool-call JSON that local models like Qwen3-Coder emit.
    """
    detected: str | None = None
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "{":
            blob = _balanced_object(text, i)
            if blob is not None:
                tool = _looks_like_tool_json(blob)
                if tool:
                    detected = detected or tool
                    i += len(blob)
                    continue
        out.append(text[i])
        i += 1
    return "".join(out), detected


def _strip_tool_call_syntax(text: str) -> tuple[str, str | None]:
    """Remove XML-like and JSON tool call syntax from text and detect tool intent.

    Returns:
        Tuple of (cleaned text, detected tool name or None).
    """
    detected_tool = None

    # Check for tool name mentions inside XML tags
    for tool_name in _TOOL_INTENT_NAMES:
        if f">{tool_name}<" in text.lower() or f"<{tool_name}" in text.lower():
            detected_tool = tool_name
            break

    # Strip complete tool call blocks (XML)
    cleaned = _TOOL_CALL_PATTERN.sub("", text)
    # Strip remaining individual tool tags
    cleaned = _TOOL_TAG_PATTERN.sub("", cleaned)
    # Strip balanced native tool-call JSON ({"name":..., "arguments":{...}}),
    # which also detects the tool name — do this before the whitelist regex so
    # the detected intent isn't lost to the regex consuming the blob first.
    cleaned, json_tool = _strip_balanced_tool_json(cleaned)
    if json_tool and not detected_tool:
        detected_tool = json_tool
    # Strip any remaining bare JSON tool invocations (fixed whitelist, fast path)
    cleaned = _JSON_TOOL_PATTERN.sub("", cleaned)
    # Clean up resulting whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned, detected_tool


def _normalize_for_match(text: str) -> str:
    """Lowercase, punctuation-free form for "did the reply say this" checks."""
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower())


def _acknowledge_directives(
    content: str, directives: list[dict[str, str]] | None,
) -> tuple[str, str | None]:
    """Make sure a reply names the goals the message just created.

    The prompt asks the entity to acknowledge them itself, and usually it does.
    When it does not, one sentence is appended rather than trusted to a
    generation: F1 is a report about an entity that said "I'm ready to execute
    the code now" and then did something else, so a reply that hides what was
    actually created is the same failure told from the operator's side. Which
    path produced the acknowledgement is recorded on the Thought.

    Returns:
        `(content, ack_path)` — ack_path is `llm`, `appended`, or None when
        there was nothing to acknowledge.
    """
    if not directives:
        return content, None

    haystack = _normalize_for_match(content)
    missing = [
        d for d in directives
        if _normalize_for_match(d.get("title", "")).strip()
        and _normalize_for_match(d["title"]).strip() not in haystack
    ]
    if not missing:
        return content, "llm"

    first = missing[0]
    titles = ", ".join(f'"{d["title"]}"' for d in missing[:2])
    extra = len(missing) - 2
    if extra > 0:
        titles += f" (and {extra} more)"
    sentence = (
        f"I've turned that into a goal: {titles}. "
        f"First step: {first.get('next_action', 'work out the first step')}."
    )
    if first.get("status") == "pending":
        sentence += " It's waiting for approval before I start."
    return f"{content.rstrip()}\n\n{sentence}", "appended"


class Thought(BaseModel):
    """A single thought in the entity's internal monologue."""

    content: str
    thought_type: str = "reflection"  # reflection, curiosity, planning, reaction, social, creative
    timestamp: float = Field(default_factory=time.time)
    emotional_context: dict[str, float] = Field(default_factory=dict)
    drive_context: dict[str, float] = Field(default_factory=dict)
    triggered_by: str = ""  # What perception or drive triggered this thought
    token_usage: dict[str, int] = Field(default_factory=dict)
    tool_intent: str | None = None  # Tool the entity tried to invoke via text
    directive_ack: str | None = None
    """How a reply came to name the goal an instruction created: `llm` when the
    model said it itself, `appended` when the acknowledgement had to be added.
    None when this reply acknowledged no directive."""


class ThoughtGenerator:
    """Generates internal monologue using the LLM with cognitive state injection.

    The thought generator is the bridge between the entity's cognitive state
    and the LLM. It packages drives, emotions, memories, and identity into
    rich context and asks the LLM to generate authentic internal monologue.
    """

    def __init__(self, llm: LLMProvider, prompt_builder: PromptBuilder | None = None) -> None:
        self._llm = llm
        self._prompt_builder = prompt_builder or PromptBuilder()

    async def generate_thought(
        self,
        context: CognitiveContext,
        perceptions: str,
        triggered_by: str = "",
    ) -> Thought:
        """Generate an internal monologue thought.

        Args:
            context: Full cognitive state (drives, emotions, memories, identity).
            perceptions: Current perceptions/inputs to think about.
            triggered_by: What triggered this thought (drive name, event, etc.).

        Returns:
            A Thought with the generated internal monologue.
        """
        messages = self._prompt_builder.build_thought_prompt(context, perceptions)
        response = await self._llm.generate(messages, max_tokens=200)

        # Strip any tool call syntax that leaked into the thought
        cleaned_content, _ = _strip_tool_call_syntax(response.content)
        if not cleaned_content or len(cleaned_content) < 5:
            cleaned_content = response.content

        # Classify the thought type based on context
        thought_type = self._classify_thought(
            context.get("drives", {}),
            triggered_by,
        )

        return Thought(
            content=cleaned_content,
            thought_type=thought_type,
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=triggered_by,
            token_usage=response.usage,
        )

    async def generate_reflection(
        self,
        context: CognitiveContext,
        action: str,
        result: str,
    ) -> Thought:
        """Generate a reflective thought about an action and its outcome.

        Args:
            context: Full cognitive state.
            action: Description of the action taken.
            result: Outcome of the action.

        Returns:
            A reflective Thought.
        """
        messages = self._prompt_builder.build_reflection_prompt(context, action, result)
        response = await self._llm.generate(messages, max_tokens=150)

        return Thought(
            content=response.content,
            thought_type="reflection",
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=f"reflection on: {action[:50]}",
            token_usage=response.usage,
        )

    async def generate_chat_response(
        self,
        context: CognitiveContext,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        max_history_turns: int | None = None,
        accepted_directives: list[dict[str, str]] | None = None,
    ) -> Thought:
        """Generate a response to a human chat message.

        The response is influenced by the entity's current emotional state,
        drives, personality, and what was already said in this conversation.

        Args:
            context: Full cognitive state.
            user_message: The human's message.
            conversation_history: Earlier turns of the conversation, oldest
                first, excluding `user_message` itself.
            max_history_turns: Optional cap on how many of those turns reach
                the prompt. None sends all of them.
            accepted_directives: Goals this message just created (`title`,
                `next_action`, `status`). The reply must name them — an
                instruction accepted silently is the same experience as an
                instruction ignored.

        Returns:
            A Thought containing the response.
        """
        messages = self._prompt_builder.build_chat_response_prompt(
            context, user_message, conversation_history, max_history_turns,
            accepted_directives,
        )
        response = await self._llm.generate(messages)

        # Strip any XML-like tool call syntax from the response
        cleaned_content, detected_tool = _strip_tool_call_syntax(response.content)

        # If the response was mostly tool syntax, provide a natural language version
        if not cleaned_content or len(cleaned_content) < 10:
            if detected_tool:
                cleaned_content = f"Let me use my {detected_tool} to do that."
            else:
                cleaned_content = response.content

        cleaned_content, ack_path = _acknowledge_directives(
            cleaned_content, accepted_directives,
        )

        return Thought(
            content=cleaned_content,
            thought_type="social",
            emotional_context=context.get("emotions", {}),
            drive_context=context.get("drives", {}),
            triggered_by=f"message from user: {user_message[:50]}",
            token_usage=response.usage,
            # Store detected tool intent so consciousness loop can act on it
            tool_intent=detected_tool,
            directive_ack=ack_path,
        )

    def _classify_thought(
        self, drives: dict[str, float], triggered_by: str,
    ) -> str:
        """Classify the type of thought based on context.

        Args:
            drives: Current drive levels.
            triggered_by: What triggered the thought.

        Returns:
            Thought type string.
        """
        if "message" in triggered_by.lower() or "chat" in triggered_by.lower():
            return "social"
        if "curiosity" in triggered_by.lower():
            return "curiosity"
        if "expression" in triggered_by.lower():
            return "creative"
        if "rest" in triggered_by.lower():
            return "reflection"

        # Classify by dominant drive
        if drives:
            dominant = max(drives.items(), key=lambda x: x[1])
            drive_to_type = {
                "curiosity": "curiosity",
                "social": "social",
                "competence": "planning",
                "autonomy": "planning",
                "novelty": "curiosity",
                "rest": "reflection",
                "expression": "creative",
            }
            return drive_to_type.get(dominant[0], "reflection")

        return "reflection"
