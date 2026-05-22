"""
orchestrator/workflow_engine.py

PURPOSE:
  LangGraph state machine implementing the Plan → Act → Reflect → Retry loop.

STATE MACHINE:
  plan_node → execute_node → critique_node ─┬─ pass (more subtasks) → execute_node
                                             ├─ pass (all done)       → respond_node
                                             ├─ retry (< max_retries) → execute_node
                                             └─ fail / max_retries    → respond_node

PUBLIC API:
  engine = WorkflowEngine(planner, executor, critic, tools)
  response = engine.run(goal)   → str (final natural language answer)
"""

import time
from typing import TypedDict, Annotated, List, Dict, Any, Optional
import operator

from utils.logger import setup_logger
from config.settings import AGENT_CONFIG

logger = setup_logger(__name__)


# ── State definition ──────────────────────────────────────────────────────────

class WorkflowState(TypedDict):
    goal          : str
    subtasks      : List[str]
    current_index : int
    results       : Annotated[List[dict], operator.add]   # accumulates via add
    retry_count   : int
    final_response: Optional[str]


# ── Workflow Engine ───────────────────────────────────────────────────────────

class WorkflowEngine:
    """
    LangGraph-powered Plan → Act → Reflect → Retry orchestrator.

    Args:
        planner  : PlannerAgent instance
        executor : ExecutorAgent instance
        critic   : CriticAgent instance
        tools    : Dict[str, callable] from tool_registry.TOOL_REGISTRY
    """

    def __init__(self, planner, executor, critic, tools: dict):
        self._planner  = planner
        self._executor = executor
        self._critic   = critic
        self._tools    = tools
        self._graph    = self._build_graph()
        logger.info("[WorkflowEngine] Initialised — LangGraph state machine ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, goal: str) -> str:
        """
        Compiles and invokes the state machine for a given goal.

        Args:
            goal : High-level user intent string.

        Returns:
            Final natural language response string.
        """
        logger.info(f"[WorkflowEngine] run() goal={goal[:80]!r}")
        t0 = time.perf_counter()

        initial_state: WorkflowState = {
            "goal":           goal,
            "subtasks":       [],
            "current_index":  0,
            "results":        [],
            "retry_count":    0,
            "final_response": None,
        }

        try:
            final_state = self._graph.invoke(initial_state)
            elapsed = time.perf_counter() - t0
            response = final_state.get("final_response") or "Task completed."
            logger.info(
                f"[WorkflowEngine] run() complete in {elapsed:.2f}s "
                f"| subtasks={len(final_state.get('subtasks', []))} "
                f"| results={len(final_state.get('results', []))}"
            )
            return response
        except Exception as e:
            logger.error(f"[WorkflowEngine] Graph invocation failed: {e}")
            return f"I encountered an error during task execution: {e}"

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self):
        """Builds and compiles the LangGraph StateGraph."""
        from langgraph.graph import StateGraph, END

        graph = StateGraph(WorkflowState)

        # Register nodes
        graph.add_node("plan_node",     self._plan_node)
        graph.add_node("execute_node",  self._execute_node)
        graph.add_node("critique_node", self._critique_node)
        graph.add_node("respond_node",  self._respond_node)

        # Fixed edges
        graph.add_edge("plan_node",     "execute_node")
        graph.add_edge("execute_node",  "critique_node")
        graph.add_edge("respond_node",  END)

        # Conditional edge from critique_node
        graph.add_conditional_edges(
            "critique_node",
            self._route_after_critique,
            {
                "execute_next": "execute_node",
                "respond":      "respond_node",
            },
        )

        graph.set_entry_point("plan_node")
        return graph.compile()

    # ── Node implementations ──────────────────────────────────────────────────

    def _plan_node(self, state: WorkflowState) -> dict:
        """Calls PlannerAgent to decompose the goal into subtasks."""
        logger.info(f"[plan_node] Planning goal={state['goal'][:60]!r}")
        subtasks = self._planner.plan(state["goal"])
        logger.info(f"[plan_node] Got {len(subtasks)} subtask(s).")
        return {
            "subtasks":      subtasks,
            "current_index": 0,
            "retry_count":   0,
        }

    def _execute_node(self, state: WorkflowState) -> dict:
        """Calls ExecutorAgent on the current subtask."""
        idx     = state["current_index"]
        subtask = state["subtasks"][idx]
        logger.info(
            f"[execute_node] Executing subtask [{idx+1}/{len(state['subtasks'])}]: "
            f"{subtask[:80]!r}"
        )
        result = self._executor.execute(subtask, self._tools)
        # Annotated list — return a single-item list; LangGraph merges via operator.add
        return {"results": [{"subtask": subtask, "index": idx, **result}]}

    def _critique_node(self, state: WorkflowState) -> dict:
        """Calls CriticAgent on the most recent execution result."""
        idx         = state["current_index"]
        subtask     = state["subtasks"][idx]
        last_result = state["results"][-1] if state["results"] else {}

        logger.info(f"[critique_node] Critiquing subtask [{idx+1}]")
        verdict = self._critic.critique(subtask, last_result)

        # Store verdict on the last result for respond_node to use
        if state["results"]:
            state["results"][-1]["verdict"] = verdict

        retry_delta = 1 if verdict["verdict"] == "retry" else 0
        return {"retry_count": state["retry_count"] + retry_delta}

    def _respond_node(self, state: WorkflowState) -> dict:
        """Synthesises a final natural language response from all results."""
        logger.info("[respond_node] Synthesising final response.")

        results_summary = "\n".join(
            f"Step {r.get('index', i)+1}: {r.get('subtask', '')}\n"
            f"  → {r.get('result', '')[:300]}"
            for i, r in enumerate(state["results"])
        )

        # Check for any failed steps
        failed = [
            r for r in state["results"]
            if r.get("verdict", {}).get("verdict") == "fail"
        ]
        if failed:
            fail_steps = ", ".join(
                str(r.get("index", "?")+1) for r in failed
            )
            prefix = f"Note: Step(s) {fail_steps} could not be completed successfully.\n\n"
        else:
            prefix = ""

        final = (
            f"{prefix}Here is what I accomplished for your goal:\n"
            f"Goal: {state['goal']}\n\n"
            f"{results_summary}"
        )
        return {"final_response": final}

    # ── Routing logic ─────────────────────────────────────────────────────────

    def _route_after_critique(self, state: WorkflowState) -> str:
        """
        Decides the next node after critique_node.

        Returns:
            "execute_next" → go to execute_node (retry or next subtask)
            "respond"      → go to respond_node (done or hard fail)
        """
        idx         = state["current_index"]
        last_result = state["results"][-1] if state["results"] else {}
        verdict     = last_result.get("verdict", {})
        v           = verdict.get("verdict", "pass") if isinstance(verdict, dict) else "pass"
        retries     = state["retry_count"]
        max_retries = AGENT_CONFIG["max_retries"]

        logger.info(
            f"[route] verdict={v!r} retry_count={retries} "
            f"current_index={idx} total={len(state['subtasks'])}"
        )

        if v == "retry" and retries < max_retries:
            logger.info(f"[route] Retrying subtask [{idx+1}] (attempt {retries+1}/{max_retries})")
            return "execute_next"   # execute_node will re-run same idx

        if v == "fail" or (v == "retry" and retries >= max_retries):
            logger.warning(
                f"[route] Subtask [{idx+1}] hard-failed or max retries reached. "
                "Moving to respond_node."
            )
            return "respond"

        # verdict == "pass" — advance to next subtask
        next_idx = idx + 1
        if next_idx < len(state["subtasks"]):
            # Mutate index in state for the next execute_node call
            state["current_index"] = next_idx
            state["retry_count"]   = 0
            logger.info(f"[route] Subtask [{idx+1}] passed. Moving to [{next_idx+1}].")
            return "execute_next"
        else:
            logger.info("[route] All subtasks complete → respond_node.")
            return "respond"
