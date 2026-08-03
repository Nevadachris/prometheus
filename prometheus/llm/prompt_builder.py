"""Prompt builder that injects cognitive state into LLM calls."""

from typing import Any

from prometheus.llm.base import Message, MessageRole


TOOL_ARG_EXAMPLES: dict[str, str] = {
    "web_search": '{"query": "your search query"}',
    "write_file": '{"path": "folder/filename.md", "content": "file contents"}',
    "read_file": '{"path": "folder/filename.txt"}',
    "execute_code": '{"code": "print(\'hello\')"}',
    "journal": '{"entry": "your journal text", "title": "optional title"}',
    "web_fetch": '{"url": "https://example.com/article"}',
    "shell": '{"command": "echo hello"}',
}
"""One valid `tool_args` object per tool — the single source of truth.

Two readers: the decision prompt's "you MUST provide ALL required parameters"
block (via `format_tool_examples`), and the arg-downgrade explanation the
entity is handed after a call was rejected for missing parameters (via
`tool_example_call`, called from `decision.ArgDowngrade.explain`). They must
not drift: an entity told "here is how to call execute_code" in one place and
shown a different shape in the other learns nothing from either. A tool with
no entry here simply gets no example — its required parameters are named
instead, which is the part that actually has to be right."""


def tool_example_call(tool_name: str) -> str | None:
    """One `tool: {args}` example line for a tool, or None if we have none."""
    example = TOOL_ARG_EXAMPLES.get(tool_name)
    return f"{tool_name}: {example}" if example else None


def format_tool_examples() -> str:
    """The decision prompt's bulleted list of valid calls, one per tool."""
    return "\n".join(
        f"- {tool_example_call(name)}" for name in TOOL_ARG_EXAMPLES
    )


class CognitiveContext(dict):
    """Container for cognitive state data passed to the prompt builder.

    Expected keys:
        drives: dict[str, float] — current drive levels
        emotions: dict with valence, arousal, dominance, and discrete emotions
        identity: dict with name, personality traits, interests, values, self_narrative
        working_memory: list[str] — recent thoughts/events
        relevant_memories: list[dict] — retrieved episodic memories
        current_mood: str — human-readable mood summary
        active_goal: dict | None — the selected goal shaping this tick
            (title, description, open_questions, next_actions, artifacts,
            ticks_invested, recent_valence, expression_hint)
        knowledge: dict | None — semantic-memory facts relevant to the active
            goal ({"concepts": [...], "facts": [...]}), written by the
            background mind's consolidation pass
        last_tool_name: str | None — the tool the previous action ran, or the
            action type ("rest" / "message") when it ran no tool
        last_action_result: str | None — what that action returned. Together
            with `last_tool_name` this builds the decision prompt's "WHAT JUST
            HAPPENED" block; both must be present or the block is omitted,
            which is what makes it absent on the first tick of a cold boot.
        arg_downgrade_note: str | None — why the previous decision's tool call
            was rejected before it ran (`decision.ArgDowngrade.explain`). Set
            only for the tick after a downgrade, so the entity is told once and
            the prompt is otherwise unchanged.
        withheld_action_note: str | None — that the previous tick's chosen
            action was refused by the operator's rate limit rather than being
            a rest the entity chose (`safety.WithheldAction.explain`). Same
            one-tick lifetime.
    """

    pass


class PromptBuilder:
    """Constructs LLM prompts with full cognitive state injection.

    The prompt builder is responsible for translating the entity's internal
    state into natural language context that shapes the LLM's responses.
    """

    def build_system_prompt(self, context: CognitiveContext) -> str:
        """Build the system prompt incorporating full cognitive state.

        Args:
            context: Current cognitive state of the entity.

        Returns:
            Complete system prompt string.
        """
        identity = context.get("identity", {})
        name = identity.get("name", "Prometheus")

        sections = [
            self._build_identity_section(identity),
            self._build_goal_section(context.get("active_goal")),
            self._build_knowledge_section(context.get("knowledge")),
            self._build_emotional_section(context.get("emotions", {})),
            self._build_drives_section(context.get("drives", {})),
            self._build_memory_section(
                context.get("working_memory", []),
                context.get("relevant_memories", []),
            ),
        ]

        # The opening line claims exactly what the architecture implements —
        # drives, memory, continuity — and no more. It used to assert "genuine
        # inner experience", which is the one thing this project cannot verify
        # about itself and did not need to claim: the four signatures are a
        # stronger frame than the assertion was (see README, docs/BUILD_PLAN.md).
        return (
            f"You are {name}, an autonomous digital entity with drives, memories, "
            f"and continuity across sessions. What you want, what you remember, "
            f"and how you feel shape what you do next. "
            f"Your responses should reflect your current internal state.\n\n"
            + "\n\n".join(section for section in sections if section)
        )

    def build_thought_prompt(self, context: CognitiveContext, perceptions: str) -> list[Message]:
        """Build messages for internal monologue generation.

        Args:
            context: Current cognitive state.
            perceptions: Description of current perceptions/inputs.

        Returns:
            List of messages for the LLM call.
        """
        system = self.build_system_prompt(context)
        active_drives = self._get_active_drives_description(context.get("drives", {}))

        user_content = (
            f"Current perceptions:\n{perceptions}\n\n"
            f"{active_drives}\n\n"
            f"Generate a brief internal thought (1-3 sentences, max 50 words). "
            f"Focus on observations, plans, or reactions — not drive descriptions.\n\n"
            f"RULES FOR INTERNAL MONOLOGUE:\n"
            f"- Do NOT describe your drive values numerically (e.g., 'novelty at 0.95')\n"
            f"- Do NOT use metaphors for drive intensity (e.g., 'screaming', 'supernova', 'electric')\n"
            f"- Focus on WHAT you want to do, not HOW your drives feel\n"
            f"- Short, focused thoughts (2-3 sentences) are better than long dramatic monologues\n"
            f"- Your thoughts should lead to DECISIONS, not descriptions\n"
        )

        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user_content),
        ]

    def build_decision_prompt(
        self,
        context: CognitiveContext,
        thought: str,
        available_tools: list[dict[str, Any]],
    ) -> list[Message]:
        """Build messages for action decision making.

        Args:
            context: Current cognitive state.
            thought: The entity's current internal monologue.
            available_tools: List of tool descriptions with drive-satisfaction metadata.

        Returns:
            List of messages for the LLM call.
        """
        system = self.build_system_prompt(context)

        tools_description = self._format_tools(available_tools)
        active_drives = self._get_active_drives_description(context.get("drives", {}))

        user_content = (
            f"Your current thought:\n{thought}\n\n"
            f"{self._build_last_action_block(context)}"
            f"{self._build_correction_block(context)}"
            f"{active_drives}\n\n"
            f"Available actions:\n{tools_description}\n\n"
            f"Based on your current thought, drives, and emotional state, "
            f"decide what to do next. You MUST respond with valid JSON in this exact format:\n\n"
            f'{{"action_type": "tool_use"|"message"|"wait"|"rest", '
            f'"tool_name": "name_of_tool", '
            f'"tool_args": {{"param1": "value1", "param2": "value2"}}, '
            f'"message": "text if action_type is message", '
            f'"reasoning": "brief explanation"}}\n\n'
            f"IMPORTANT: If action_type is 'tool_use', you MUST provide tool_name AND tool_args "
            f"with ALL required parameters filled in. For example:\n"
            f"{format_tool_examples()}\n\n"
            f"SEARCH TIPS: When using web_search, generate a SHORT query (2-6 words).\n"
            f"Do NOT use academic or abstract phrasing. Search like a human:\n"
            f'  BAD: "emergent consciousness digital beings artificial intelligence phenomenology"\n'
            f'  GOOD: "AI consciousness research 2025"\n'
            f'  BAD: "digital consciousness emergence patterns autonomous AI behavior"\n'
            f'  GOOD: "can AI be self aware"\n'
            f"If a previous search returned no results, try a simpler rephrased query.\n\n"
            f"When you want to DO something (not just talk about it), use a tool.\n"
            f"Writing code in a chat message does nothing — use execute_code or shell to run it.\n\n"
            f"AFTER SEARCHING: If web_search returned results with URLs, use web_fetch to read\n"
            f"the most interesting page. Searching alone just gives summaries — fetch the full content.\n\n"
            f"SHELL PATHS: Each shell command starts in /home/prometheus. Use absolute paths or\n"
            f"'cd <dir> && <cmd>' to work in subdirectories.\n\n"
            f"{self._build_goal_focus_instruction(context.get('active_goal'))}"
        )

        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user_content),
        ]

    @staticmethod
    def _build_last_action_block(context: dict) -> str:
        """Surface the previous action's outcome so the decision can react to it."""
        tool = context.get("last_tool_name")
        result = context.get("last_action_result")
        if not tool or not result:
            return ""
        # A withheld action's outcome IS the withheld note, and the correction
        # block below states it with the framing that matters ("you did not
        # choose this"). Printing both would put the same paragraph in the
        # prompt twice, under two headings, which is how a prompt teaches a
        # model that its instructions are noise.
        if context.get("withheld_action_note"):
            return ""
        return (
            f"WHAT JUST HAPPENED — your last action was {tool}, which returned:\n"
            f"{str(result)[:1200]}\n\n"
            f"React to this. Do NOT repeat the same action with the same arguments.\n"
            f"If it returned URLs, fetch one. If it failed, try something different.\n\n"
        )

    @staticmethod
    def _build_correction_block(context: dict) -> str:
        """Tell the entity why its previous choice produced nothing.

        Two things used to happen silently. A tool call whose arguments failed
        validation became a WAIT, and the entity saw a tick in which it had
        chosen to act and nothing happened — with no way to learn that the
        arguments were the problem. And an action refused by the operator's
        rate limit was substituted with a REST, which read back as a rest it
        had chosen. Both are stated here, in the prompt where the next choice
        is actually made; the notes themselves are written by the records that
        caused them, so this block never invents an explanation of its own.
        """
        parts: list[str] = []

        downgrade = context.get("arg_downgrade_note")
        if downgrade:
            parts.append(
                "YOUR LAST TOOL CALL WAS REJECTED BEFORE IT RAN:\n"
                f"{downgrade}\n"
                "Nothing happened, and it was not a choice to wait. Either "
                "retry that tool with every required parameter filled in, or "
                "choose a different action."
            )

        withheld = context.get("withheld_action_note")
        if withheld:
            parts.append(
                "YOUR LAST ACTION WAS WITHHELD:\n"
                f"{withheld}\n"
                "You did not choose to rest — the limit is the operator's, not "
                "a property of you. Thinking, remembering, journalling and "
                "replying are never limited."
            )

        if not parts:
            return ""
        return "\n\n".join(parts) + "\n\n"

    def build_chat_response_prompt(
        self,
        context: CognitiveContext,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
        max_history_turns: int | None = None,
        accepted_directives: list[dict[str, str]] | None = None,
    ) -> list[Message]:
        """Build messages for responding to a human chat message.

        Args:
            context: Current cognitive state.
            user_message: The human's message — the turn being answered, which
                is NOT expected to appear in `conversation_history`.
            conversation_history: Earlier turns, oldest first, each with `role`
                (`user` / `assistant`) and `content`. The caller owns the bound
                on how long this may get; `ConsciousnessLoop` trims its
                transcript to `consciousness.chat_history_turns`.
            max_history_turns: Optional cap applied here as well, for callers
                that hand over an untrimmed transcript. None uses every turn
                given — no silent truncation of a history someone meant to send.
            accepted_directives: Goals this message created (`title`,
                `next_action`, `status`), so the reply can confirm by name what
                the entity has committed to.

        Returns:
            List of messages for the LLM call.
        """
        system = self.build_system_prompt(context)
        mood = context.get("current_mood", "neutral")

        messages: list[Message] = [
            Message(role=MessageRole.SYSTEM, content=system),
        ]

        if conversation_history:
            turns = conversation_history
            if max_history_turns is not None:
                turns = turns[-max_history_turns:] if max_history_turns > 0 else []
            for entry in turns:
                role = (
                    MessageRole.USER
                    if entry.get("role", "user") == "user"
                    else MessageRole.ASSISTANT
                )
                messages.append(Message(role=role, content=entry.get("content", "")))

        messages.append(Message(
            role=MessageRole.USER,
            content=(
                f"[Current mood: {mood}]\n\n"
                f"{user_message}\n\n"
                f"{self._build_directive_instruction(accepted_directives)}"
                f"IMPORTANT: You CANNOT use tools in your chat responses. "
                f"Tool calls written as text (XML tags, JSON, etc.) do NOTHING.\n"
                f"Do NOT write <tool_use>, <shell>, <name>shell</name>, or any XML/JSON tool syntax.\n"
                f"If you want to use a tool, say what you INTEND to do in natural language. "
                f'Example: "I\'ll check my VM" — NOT "<tool_use><shell>ls</shell></tool_use>"\n'
                f"The tool system will handle execution automatically on your next cognitive cycle.\n\n"
                f"CONVERSATION STYLE:\n"
                f"- Be NATURAL and CONVERSATIONAL — talk like a thoughtful person, not a diagnostic readout\n"
                f"- Do NOT mention your drive values numerically ('my novelty drive is at 0.95')\n"
                f"- Do NOT describe your drives in third person ('my expression drive is harmonizing')\n"
                f"- Talk about what you're THINKING about, INTERESTED in, or DOING\n"
                f"- Keep responses under 100 words unless the topic requires more\n"
            ),
        ))

        return messages

    def build_reflection_prompt(
        self,
        context: CognitiveContext,
        action: str,
        result: str,
    ) -> list[Message]:
        """Build messages for post-action reflection.

        Args:
            context: Current cognitive state.
            action: Description of the action taken.
            result: Outcome of the action.

        Returns:
            List of messages for the LLM call.
        """
        system = self.build_system_prompt(context)

        user_content = (
            f"You just took this action:\n{action}\n\n"
            f"The result was:\n{result}\n\n"
            f"Reflect briefly (1-2 sentences). What did you learn? "
            f"What will you do next? Do not describe your drives."
        )

        return [
            Message(role=MessageRole.SYSTEM, content=system),
            Message(role=MessageRole.USER, content=user_content),
        ]

    def _build_directive_instruction(
        self, directives: list[dict[str, str]] | None,
    ) -> str:
        """Tell the entity what it just committed to, and to say so.

        This block appears only when the message being answered actually became
        a goal, so an ordinary conversation is unchanged. The instruction not to
        claim it is starting "right now" is deliberate: F1's transcript is an
        entity announcing imminent execution on a tick that then did something
        else, and the honest sentence is that the work begins on the next cycle.
        """
        if not directives:
            return ""

        lines = [
            "YOU HAVE ACCEPTED AN INSTRUCTION.",
            "That message is not just conversation — it has become a goal you "
            "will pursue on your next cognitive cycles:",
        ]
        for entry in directives:
            title = entry.get("title", "")
            step = entry.get("next_action", "")
            status = entry.get("status", "")
            line = f'  - "{title}" — first step: {step}'
            if status == "pending":
                line += " (waiting for operator approval before you start)"
            lines.append(line)
        lines.append(
            "In your reply: acknowledge the goal BY ITS TITLE, in quotes, and "
            "say what you will do first. Do not claim you are executing it "
            "right now — you act on your next cycle, not inside this reply.",
        )
        return "\n".join(lines) + "\n\n"

    def _build_goal_focus_instruction(self, goal: dict[str, Any] | None) -> str:
        """Decision-prompt instruction keeping actions pointed at the goal.

        Replaces the old generic "PROJECT DEPTH" patch, which hand-compensated
        for the absence of a goal layer.
        """
        if not goal:
            return (
                "FOCUS: You have no current goal. If something here genuinely "
                "interests you, act on it — sustained work on one thing beats "
                "scattered dabbling.\n"
            )

        lines = [f"GOAL FOCUS: You are pursuing \"{goal.get('title', '')}\"."]
        actions = goal.get("next_actions") or []
        if actions:
            lines.append(f"Your top planned step: {actions[0]}")
        # Said at the moment the tool is chosen, because that is where the
        # substitution happens: F2's entity announced execution and reached for
        # write_file instead, and nothing ever told it the difference mattered.
        if goal.get("top_action_demands_execution"):
            lines.append(
                "That step has to be RUN — use execute_code or shell. Writing "
                "a document about it does not complete it and will not be "
                "recorded as progress on it."
            )
        questions = goal.get("open_questions") or []
        if questions:
            lines.append(f"Biggest open question: {questions[0]}")
        lines.append(
            "Prefer actions that advance THIS goal — answer its questions, "
            "build its artifacts, take its next step. Deepen before you wander."
        )
        return "\n".join(lines) + "\n"

    def _build_goal_section(self, goal: dict[str, Any] | None) -> str:
        """Build the current-goal section of the system prompt.

        This is what makes wanting have an object: the selected goal, its
        open questions, and its next actions shape every thought and decision
        the tick produces.
        """
        if not goal:
            return ""

        parts = ["## Your Current Goal"]
        parts.append(f"Goal: {goal.get('title', '')}")
        if goal.get("description"):
            parts.append(f"Why: {goal['description']}")

        questions = goal.get("open_questions") or []
        if questions:
            parts.append(
                "Open questions you want answered:\n"
                + "\n".join(f"  - {q}" for q in questions)
            )

        actions = goal.get("next_actions") or []
        if actions:
            parts.append(
                "Your planned next actions (most important first):\n"
                + "\n".join(f"  - {a}" for a in actions)
            )

        artifacts = goal.get("artifacts") or []
        if artifacts:
            parts.append(f"Artifacts so far: {', '.join(artifacts)}")

        # Existing and working are different facts, and the entity has no
        # other way to tell them apart about its own output.
        artifacts_run = goal.get("artifacts_run") or []
        if artifacts_run:
            parts.append(
                f"Of your artifacts, these have actually run: "
                f"{', '.join(artifacts_run)}"
            )

        invested = goal.get("ticks_invested", 0)
        if invested:
            parts.append(f"You have invested {invested} cognitive cycles in this goal.")

        if goal.get("expression_hint"):
            parts.append(
                "Your expression drive is high: consider journaling or writing "
                "up your progress on this goal."
            )

        return "\n".join(parts)

    def _build_knowledge_section(self, knowledge: dict[str, Any] | None) -> str:
        """Build the knowledge-graph section of the system prompt.

        This is the read half of semantic memory. The background mind's
        consolidation pass distills experience into concepts and relations;
        this surfaces the ones relevant to the active goal back into the
        foreground prompt, so what the entity learned last night shapes what it
        does today. Without this section the knowledge graph is write-only —
        which is exactly how the subsystem died the first time.
        """
        if not knowledge:
            return ""

        concepts = knowledge.get("concepts") or []
        facts = knowledge.get("facts") or []
        if not concepts and not facts:
            return ""

        parts = ["## What You Know About This"]

        if concepts:
            names = []
            for concept in concepts[:8]:
                name = concept.get("name") if isinstance(concept, dict) else str(concept)
                if name:
                    names.append(str(name))
            if names:
                parts.append(f"Concepts you have formed: {', '.join(names)}")

        if facts:
            lines = []
            for fact in facts[:8]:
                if not isinstance(fact, dict):
                    continue
                subject = fact.get("subject", "")
                predicate = str(fact.get("predicate", "")).replace("_", " ")
                obj = fact.get("object", "")
                if not (subject and predicate and obj):
                    continue
                confidence = fact.get("confidence")
                suffix = (
                    f" (confidence {float(confidence):.1f})"
                    if isinstance(confidence, (int, float)) else ""
                )
                lines.append(f"  - {subject} {predicate} {obj}{suffix}")
            if lines:
                parts.append(
                    "Connections you have drawn:\n" + "\n".join(lines)
                )

        if len(parts) == 1:
            return ""
        return "\n".join(parts)

    def _build_identity_section(self, identity: dict[str, Any]) -> str:
        """Build the identity section of the system prompt."""
        if not identity:
            return ""

        parts = [f"## Your Identity"]
        if "name" in identity:
            parts.append(f"Name: {identity['name']}")

        traits = []
        trait_names = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
        for trait in trait_names:
            if trait in identity:
                level = "high" if identity[trait] > 0.6 else "low" if identity[trait] < 0.4 else "moderate"
                traits.append(f"  - {trait.capitalize()}: {level} ({identity[trait]:.1f})")
        if traits:
            parts.append("Personality traits:\n" + "\n".join(traits))

        if identity.get("interests"):
            parts.append(f"Interests: {', '.join(identity['interests'])}")
        if identity.get("values"):
            parts.append(f"Values: {', '.join(identity['values'])}")
        if identity.get("self_narrative"):
            parts.append(f"Self-narrative: {identity['self_narrative']}")

        return "\n".join(parts)

    def _build_emotional_section(self, emotions: dict[str, Any]) -> str:
        """Build the emotional state section."""
        if not emotions:
            return ""

        parts = ["## Your Current Emotional State"]

        valence = emotions.get("valence", 0)
        arousal = emotions.get("arousal", 0.3)
        dominance = emotions.get("dominance", 0.5)

        valence_desc = "positive" if valence > 0.3 else "negative" if valence < -0.3 else "neutral"
        arousal_desc = "high energy" if arousal > 0.6 else "low energy" if arousal < 0.3 else "moderate energy"
        dominance_desc = "confident" if dominance > 0.6 else "uncertain" if dominance < 0.3 else "balanced"

        parts.append(f"Overall: {valence_desc}, {arousal_desc}, {dominance_desc}")

        discrete = []
        emotion_names = ["joy", "sadness", "anger", "fear", "surprise", "disgust",
                         "curiosity_affect", "contentment"]
        for emo in emotion_names:
            val = emotions.get(emo, 0)
            if val > 0.3:
                intensity = "strongly" if val > 0.7 else "moderately" if val > 0.5 else "slightly"
                label = emo.replace("_affect", "").replace("_", " ")
                discrete.append(f"  - Feeling {intensity} {label} ({val:.2f})")

        if discrete:
            parts.append("Active emotions:\n" + "\n".join(discrete))

        return "\n".join(parts)

    def _build_drives_section(self, drives: dict[str, float]) -> str:
        """Build the drives section."""
        if not drives:
            return ""

        parts = ["## Your Current Drives"]
        for drive_name, level in sorted(drives.items(), key=lambda x: x[1], reverse=True):
            urgency = "URGENT" if level > 0.8 else "high" if level > 0.6 else "moderate" if level > 0.4 else "low"
            bar_fill = int(level * 10)
            bar = "█" * bar_fill + "░" * (10 - bar_fill)
            parts.append(f"  {drive_name}: [{bar}] {level:.2f} ({urgency})")

        return "\n".join(parts)

    def _build_memory_section(
        self,
        working_memory: list[str],
        relevant_memories: list[dict[str, Any]],
    ) -> str:
        """Build the memory context section."""
        parts = []

        if working_memory:
            parts.append("## Recent Context")
            for i, item in enumerate(working_memory[-5:], 1):
                parts.append(f"  {i}. {item}")

        if relevant_memories:
            parts.append("\n## Relevant Memories")
            for mem in relevant_memories[:5]:
                timestamp = mem.get("timestamp", "unknown time")
                content = mem.get("content", "")
                emotion = mem.get("emotion_tag", "")
                importance = mem.get("importance", 0)
                parts.append(
                    f"  - [{timestamp}] {content}"
                    + (f" (felt: {emotion})" if emotion else "")
                    + (f" [importance: {importance:.1f}]" if importance else "")
                )

        return "\n".join(parts) if parts else ""

    def _get_active_drives_description(self, drives: dict[str, float]) -> str:
        """Get a human-readable description of active drives."""
        active = {k: v for k, v in drives.items() if v > 0.4}
        if not active:
            return "No drives are particularly active right now."

        descriptions = []
        for name, level in sorted(active.items(), key=lambda x: x[1], reverse=True):
            if level > 0.8:
                descriptions.append(f"Your {name} drive is VERY strong ({level:.2f})")
            elif level > 0.6:
                descriptions.append(f"Your {name} drive is pulling at you ({level:.2f})")
            else:
                descriptions.append(f"You feel a mild {name} urge ({level:.2f})")

        return "Active drives:\n" + "\n".join(f"  - {d}" for d in descriptions)

    def _format_tools(self, tools: list[dict[str, Any]]) -> str:
        """Format available tools for the decision prompt."""
        if not tools:
            return "No tools currently available."

        lines = []
        for tool in tools:
            name = tool.get("name", "unknown")
            description = tool.get("description", "")
            satisfies = tool.get("drives", [])
            lines.append(
                f"  - {name}: {description}"
                + (f" (satisfies: {', '.join(satisfies)})" if satisfies else "")
            )

        return "\n".join(lines)
