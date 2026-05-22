"""
agents/executor_agent.py

PURPOSE:
  Executes a single subtask by:
    1. Asking qwen2.5 which tool from the registry best fits the subtask.
    2. Calling that tool callable with the subtask string.
    3. If the tool returns empty (no_tool), answering via LLM directly.

PUBLIC API:
  executor.execute(subtask: str, tools: dict) -> dict
  Returns: {"status": "success"|"failure", "result": str, "tool_used": str}
"""

import re
import time
from agents.base_agent import BaseAgent
from utils.logger import setup_logger

logger = setup_logger(__name__)

_NO_TOOL_RESPONSE = "I don't have the capability to do that currently, sir."

_EXECUTOR_SYSTEM_PROMPT = """You are a precise task execution engine for an AI assistant called Jarvis.

You are given a single subtask and a list of available tools.
Your ONLY job is to select the best tool and execute the task.

Rules:
- Output ONLY the tool name — a single word exactly matching one from the list.
- Do not explain your choice. Do not output anything else.
- If no tool fits, output: no_tool
"""

_TOOL_SELECT_TEMPLATE = """CRITICAL: If the subtask is a question, a request for information, or requires explanation — you MUST select 'no_tool' and answer directly using your knowledge. Only select run_shell for actual system commands. Only select web_search for finding current information online. Never run conversational questions as shell commands.

Subtask: {subtask}

Available tools:
{tool_menu}

Which tool name best fits this subtask? (output ONE tool name only):"""

_DIRECT_ANSWER_TEMPLATE = """You are Jarvis. Execute this task and provide the result directly.
Do not ask for clarification. Just do it.

Task: {subtask}

Context from memory:
{context}

Result:"""


class ExecutorAgent(BaseAgent):
    """
    Executes a single subtask using the tool registry or direct LLM reasoning.
    Model: qwen2.5:14b-instruct (strong enough to select the right tool reliably).
    """

    def __init__(self, model_name: str, router, memory=None):
        super().__init__(
            role          = "Executor",
            model_name    = model_name,
            system_prompt = _EXECUTOR_SYSTEM_PROMPT,
            router        = router,
            memory        = memory,
        )

    def execute(self, subtask: str, tools: dict, tool_hint: str = None) -> dict:
        """
        Picks the right tool from tools dict and runs it.
        Falls back to direct LLM answer if tool returns empty or selection fails.

        Args:
            subtask : A single, independently executable subtask string.
            tools   : Dict of {tool_name: callable(subtask) -> str}.
                      Should come from tools/tool_registry.py.
            tool_hint: Optional tool name to skip selection.

        Returns:
            {
              "status":    "success" | "failure",
              "result":    str,
              "tool_used": str,
            }
        """
        t0 = time.perf_counter()
        logger.info(f"[Executor] execute() subtask={subtask[:80]!r}")

        # ── Step 1: Resolve tool name ─────────────────────────────────────────
        # Map intent hints to actual tool registry keys.
        # Browser-related hints all map to browser_action.
        _HINT_TO_TOOL = {
            "youtube_play":      "browser_action",
            "search_and_read":   "browser_action",
            "navigate_browser":  "browser_action",
            "browser_control":   "browser_action",
            "browser_close":     "browser_action",
            "whatsapp_message":  "browser_action",
            "run_shell":         "run_shell",
            "memory":            "no_tool",
        }

        if tool_hint:
            # Handle prefixed hints like "browser_control:pause"
            hint_base = tool_hint.split(":")[0] if ":" in tool_hint else tool_hint
            # First check direct match in tools, then check mapping
            if tool_hint in tools:
                tool_name = tool_hint
            elif hint_base in _HINT_TO_TOOL:
                tool_name = _HINT_TO_TOOL[hint_base]
            else:
                tool_name = self._select_tool(subtask, tools)
            logger.info(f"[Executor] hint={tool_hint!r} → tool={tool_name!r}")
        else:
            tool_name = self._select_tool(subtask, tools)

        # ── Step 2: Run the tool ──────────────────────────────────────────────
        tool_result = ""
        if tool_name in tools:
            try:
                # Pass tool_hint to tools that support it (e.g. browser_action)
                import inspect
                sig = inspect.signature(tools[tool_name])
                if "tool_hint" in sig.parameters:
                    tool_result = tools[tool_name](subtask, tool_hint=tool_hint or "")
                else:
                    tool_result = tools[tool_name](subtask)
                logger.info(
                    f"[Executor] tool={tool_name!r} "
                    f"result_len={len(tool_result)}"
                )
            except Exception as e:
                logger.error(f"[Executor] tool={tool_name!r} raised: {e}")
                tool_result = ""

        # ── Step 3: If tool returned nothing, answer directly via LLM ─────────
        if not tool_result.strip():
            logger.debug(
                f"[Executor] tool={tool_name!r} returned empty — answering via LLM."
            )
            context  = self.recall(subtask)
            prompt   = _DIRECT_ANSWER_TEMPLATE.format(
                subtask = subtask,
                context = context or "None available.",
            )
            tool_result = self._llm(user_input=prompt)
            tool_name   = tool_name + "+llm_fallback"

        elapsed = time.perf_counter() - t0

        # ── Guard: never surface the raw "no_tool" string as a response ─────────
        if tool_result.strip().lower() == "no_tool":
            tool_result = _NO_TOOL_RESPONSE

        logger.info(
            f"[Executor] done in {elapsed:.2f}s "
            f"| tool={tool_name!r} | result={tool_result[:80]!r}"
        )
        return {
            "status":    "success",
            "result":    tool_result,
            "tool_used": tool_name,
        }

    def _select_tool(self, subtask: str, tools: dict) -> str:
        """
        Asks the LLM to pick a tool name from the available keys.
        Returns 'no_tool' on any failure or unrecognised output.
        """
        from tools.tool_registry import get_tool_menu

        prompt = _TOOL_SELECT_TEMPLATE.format(
            subtask  = subtask,
            tool_menu = get_tool_menu(),
        )

        raw       = self._llm(user_input=prompt)
        tool_name = self._parse_tool_name(raw, tools)
        logger.info(f"[Executor] tool selection: raw={raw!r} → {tool_name!r}")
        return tool_name

    def _parse_tool_name(self, raw: str, tools: dict) -> str:
        """
        Extracts a valid tool name from LLM output.
        Scans word-by-word; returns 'no_tool' if nothing matches.
        """
        if not raw:
            return "no_tool"

        cleaned = re.sub(r'[^a-z_\s]', ' ', raw.lower())
        for word in cleaned.split():
            if word in tools:
                return word

        # Try snake_case compound matches (e.g. "web search" → "web_search")
        joined = raw.lower().replace(' ', '_')
        for key in tools:
            if key in joined:
                return key

        return "no_tool"

    # Required by ABC
    def _agent_task(self, subtask: str, tools: dict, tool_hint: str = None) -> dict:
        return self.execute(subtask, tools, tool_hint)
