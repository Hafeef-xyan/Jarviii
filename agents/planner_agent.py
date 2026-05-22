"""
agents/planner_agent.py

PURPOSE:
  Decomposes a high-level goal into an ordered list of independently
  executable subtasks. Uses qwen2.5:14b for planning quality.

PUBLIC API:
  planner.plan(goal: str) -> list[str]
"""

import re
import time
from agents.base_agent import BaseAgent
from utils.logger import setup_logger

logger = setup_logger(__name__)

_PLANNER_SYSTEM_PROMPT = """You are a precise task decomposition engine for an AI assistant called Jarvis.

Your ONLY job is to break a goal into an ordered list of concrete, independently executable subtasks.

Rules:
- Output ONLY a numbered list. No preamble, no summary, no extra text.
- Each step must be a single, self-contained action sentence.
- Use the minimum number of steps necessary. No filler steps.
- Steps must be executable in order without external clarification.
- If the goal is already a single action, output a list with exactly 1 item.

Example output format:
1. Search the web for current Python version.
2. Read the file requirements.txt.
3. Compare the versions and report differences.
"""

_PLAN_PROMPT_TEMPLATE = """Goal: {goal}

Relevant context:
{context}

Decompose this goal into numbered subtasks:"""


class PlannerAgent(BaseAgent):
    """
    Breaks a high-level goal into an ordered subtask list.
    Model: qwen2.5:14b-instruct (reasoning quality planner).
    """

    def __init__(self, model_name: str, router, memory=None):
        super().__init__(
            role          = "Planner",
            model_name    = model_name,
            system_prompt = _PLANNER_SYSTEM_PROMPT,
            router        = router,
            memory        = memory,
        )

    def plan(self, goal: str) -> list[str]:
        """
        Sends the goal to qwen2.5 and returns an ordered list of subtask strings.

        Args:
            goal : High-level user intent (e.g. "Summarize the project README
                   and email it to my team").

        Returns:
            list[str]: Ordered subtask strings, each independently executable.
                       Falls back to [goal] on any failure.
        """
        t0      = time.perf_counter()
        context = self.recall(goal)

        prompt = _PLAN_PROMPT_TEMPLATE.format(
            goal    = goal,
            context = context or "None available.",
        )

        logger.info(f"[Planner] Planning goal={goal[:80]!r}")

        raw = self._llm(user_input=prompt)
        subtasks = self._parse_plan(raw)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[Planner] plan() → {len(subtasks)} subtask(s) in {elapsed:.2f}s"
        )
        for i, s in enumerate(subtasks, 1):
            logger.debug(f"  Step {i}: {s}")

        return subtasks

    def _parse_plan(self, raw: str) -> list[str]:
        """
        Extracts numbered list items from the LLM output.
        Robust to variations in numbering style (1. / 1) / 1:).
        Returns [raw] as a single-item fallback if parsing yields nothing.
        """
        if not raw:
            return []

        # Match lines that start with a number followed by . ) or :
        lines = re.findall(
            r'^\s*\d+[\.\):\-]\s*(.+)',
            raw,
            re.MULTILINE,
        )

        if lines:
            return [line.strip() for line in lines if line.strip()]

        # Fallback: treat each non-empty line as a step
        fallback = [l.strip() for l in raw.splitlines() if l.strip()]
        return fallback if fallback else [raw.strip()]

    # Required by ABC
    def _agent_task(self, goal: str) -> list[str]:
        return self.plan(goal)
