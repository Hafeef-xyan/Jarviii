"""
agents/critic_agent.py

PURPOSE:
  Evaluates an executor's result against the original subtask.
  Uses llama3.1:8b — fast, good at neutral evaluation.

  Verdict meanings:
    pass   → result is acceptable, move to next subtask
    retry  → result is wrong/incomplete, re-execute the same subtask
    fail   → result is fundamentally wrong and retry won't help

PUBLIC API:
  critic.critique(subtask: str, result: dict) -> dict
  Returns: {"verdict": "pass"|"retry"|"fail", "reason": str, "confidence": float}
"""

import re
import time
from agents.base_agent import BaseAgent
from utils.logger import setup_logger

logger = setup_logger(__name__)

_CRITIC_SYSTEM_PROMPT = """You are a strict but fair quality evaluator for an AI task execution system.

You are given a SUBTASK and a RESULT. Your job is to decide if the result adequately completes the subtask.

Output EXACTLY this JSON (nothing else):
{"verdict": "<pass|retry|fail>", "reason": "<one sentence>", "confidence": <0.0 to 1.0>}

Verdict meanings:
  pass   — Result fully or adequately answers/completes the subtask.
  retry  — Result is incomplete, vague, or partially wrong. Re-running may fix it.
  fail   — Result is fundamentally incorrect and retrying will not help.

Be strict but practical. A partial answer that covers the main point should pass.
"""

_CRITIQUE_TEMPLATE = """SUBTASK:
{subtask}

RESULT:
{result}

Tool used: {tool_used}

Evaluate and output JSON verdict:"""


class CriticAgent(BaseAgent):
    """
    Evaluates executor results and decides: pass, retry, or fail.
    Model: llama3.1:8b — neutral, structured output, fast.
    """

    def __init__(self, model_name: str, router, memory=None):
        super().__init__(
            role          = "Critic",
            model_name    = model_name,
            system_prompt = _CRITIC_SYSTEM_PROMPT,
            router        = router,
            memory        = memory,
        )

    def critique(self, subtask: str, result: dict) -> dict:
        """
        Evaluates an executor result against the original subtask.

        Args:
            subtask : The subtask that was executed.
            result  : ExecutorAgent.execute() output dict with
                      keys: status, result, tool_used.

        Returns:
            {
              "verdict":    "pass" | "retry" | "fail",
              "reason":     str,
              "confidence": float,
            }
        """
        t0 = time.perf_counter()
        logger.info(
            f"[Critic] critique() subtask={subtask[:60]!r} "
            f"| status={result.get('status')}"
        )

        # If executor itself reported failure, skip LLM and fast-fail
        if result.get("status") == "failure":
            logger.info("[Critic] Executor reported failure → verdict=retry")
            return {
                "verdict":    "retry",
                "reason":     "Executor reported an execution failure.",
                "confidence": 0.9,
            }

        prompt = _CRITIQUE_TEMPLATE.format(
            subtask  = subtask,
            result   = result.get("result", "")[:1500],  # cap for token budget
            tool_used = result.get("tool_used", "unknown"),
        )

        raw     = self._llm(user_input=prompt)
        verdict = self._parse_verdict(raw)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[Critic] verdict={verdict['verdict']!r} "
            f"confidence={verdict['confidence']:.2f} "
            f"in {elapsed:.2f}s | reason={verdict['reason']!r}"
        )
        return verdict

    def _parse_verdict(self, raw: str) -> dict:
        """
        Parses the LLM JSON response into a verdict dict.
        Falls back to 'pass' with low confidence on any parse failure
        so the workflow doesn't deadlock on a malformed critic response.
        """
        _default = {"verdict": "pass", "reason": "Could not parse critic output.", "confidence": 0.4}

        if not raw:
            return _default

        try:
            import json
            # Extract the first {...} block in the output
            m = re.search(r'\{[^{}]+\}', raw, re.DOTALL)
            if not m:
                return _default
            data = json.loads(m.group())
            verdict    = str(data.get("verdict", "pass")).lower().strip()
            reason     = str(data.get("reason", "")).strip()
            confidence = float(data.get("confidence", 0.5))

            if verdict not in ("pass", "retry", "fail"):
                verdict = "pass"
            confidence = max(0.0, min(1.0, confidence))

            return {"verdict": verdict, "reason": reason, "confidence": confidence}

        except Exception as e:
            logger.warning(f"[Critic] JSON parse error: {e} | raw={raw[:100]!r}")
            return _default

    # Required by ABC
    def _agent_task(self, subtask: str, result: dict) -> dict:
        return self.critique(subtask, result)
