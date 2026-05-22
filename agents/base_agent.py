"""
agents/base_agent.py

PURPOSE:
  Abstract base class for all Jarvis agents (Planner, Executor, Critic).
  Wraps LLMRouter so every agent automatically uses the correct Ollama model.
  Provides recall() for context injection from ChromaDB before every task.

ALL AGENTS INHERIT THIS — never call OllamaClient directly from an agent.
"""

import time
from abc import ABC, abstractmethod
from utils.logger import setup_logger
from memory.memory_manager import MemoryManager

from memory.memory_manager import MemoryManager

logger = setup_logger(__name__)

class BaseAgent(ABC):
    """
    Abstract base for all Jarvis agents.

    Args:
        role          : Human-readable role label (e.g. "Planner").
        model_name    : Ollama model string to use for this agent.
        system_prompt : System prompt defining agent personality and constraints.
        router        : LLMRouter instance (injected by AgentManager).
    """

    def __init__(
        self,
        role          : str,
        model_name    : str,
        system_prompt : str,
        router,                # LLMRouter — typed loosely to avoid circular import
        memory        = None,  # MemoryManager passed in
    ):
        self.role          = role
        self.model_name    = model_name
        self.system_prompt = system_prompt
        self._router       = router
        self._memory       = memory
        logger.info(f"[{self.role}] Initialised → model={self.model_name}")

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, task: str) -> dict:
        """
        Generic task runner used for simple single-shot agent invocations.
        Injects memory context, calls the LLM, measures timing.

        Returns:
            {
              "status":      "success" | "failure",
              "result":      str,
              "confidence":  float,      # 0.0–1.0 heuristic based on response length
              "next_action": "continue" | "retry" | "stop",
            }
        """
        context = self.recall(task)
        augmented_task = f"{task}\n\nRelevant memory:\n{context}" if context else task

        t0 = time.perf_counter()
        try:
            result = self._router.route(
                user_input    = augmented_task,
                system_prompt = self.system_prompt,
            )
            elapsed    = time.perf_counter() - t0
            response   = result.get("response", "")
            confidence = min(1.0, len(response) / 500)   # naive proxy
            logger.info(
                f"[{self.role}] run() done in {elapsed:.2f}s "
                f"| model={result.get('model_used')} "
                f"| confidence={confidence:.2f}"
            )
            return {
                "status":      "success",
                "result":      response,
                "confidence":  confidence,
                "next_action": "continue",
            }
        except Exception as e:
            logger.error(f"[{self.role}] run() error: {e}")
            return {
                "status":      "failure",
                "result":      str(e),
                "confidence":  0.0,
                "next_action": "retry",
            }

    def recall(self, query: str) -> str:
        """
        Retrieves relevant memory context from ChromaDB.
        Injected before every task so agents have persistent knowledge.

        Returns:
            Formatted context string, or "" if memory is empty.
        """
        if not self._memory:
            return ""
        ctx = self._memory.recall(query)
        if ctx:
            logger.debug(f"[{self.role}] recall() injecting {len(ctx)} chars context.")
        return ctx

    # ── LLM call helper ───────────────────────────────────────────────────────

    def _llm(
        self,
        user_input    : str,
        system_prompt : str = None,
        history       : list = None,
    ) -> str:
        """
        Calls LLMRouter.direct_chat() with this agent's specific model —
        bypasses phi3 classification entirely for faster inference.

        Returns the response string.
        """
        prompt = system_prompt or self.system_prompt
        result = self._router.direct_chat(
            user_input    = user_input,
            system_prompt = prompt,
            model_name    = self.model_name,
            history       = history,
        )
        return result.get("response", "")

    # ── Subclasses must implement ─────────────────────────────────────────────

    @abstractmethod
    def _agent_task(self, *args, **kwargs):
        """
        Agent-specific task method.
        Defined by PlannerAgent.plan(), ExecutorAgent.execute(), etc.
        """
        ...
