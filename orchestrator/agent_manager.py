"""
orchestrator/agent_manager.py

PURPOSE:
  Factory that instantiates all agents, wires them together,
  and builds the WorkflowEngine. Single entry point for the
  intent_router.py to get a ready-to-use WorkflowEngine.

USAGE:
  from orchestrator.agent_manager import AgentManager
  am     = AgentManager(router)
  engine = am.workflow_engine
  engine.run(goal)        → str response
  executor = am.executor
  executor.execute(...)   → dict (for single-tool path)
"""

from utils.logger import setup_logger
from config.settings import AGENT_CONFIG
from agents.planner_agent  import PlannerAgent
from agents.executor_agent import ExecutorAgent
from agents.critic_agent   import CriticAgent
from orchestrator.workflow_engine import WorkflowEngine
from tools.tool_registry import TOOL_REGISTRY

logger = setup_logger(__name__)


class AgentManager:
    """
    Constructs and owns all agent instances + the WorkflowEngine.

    Args:
        router : LLMRouter instance — passed down to every agent so
                 all LLM calls are routed through the same router.
    """

    def __init__(self, router, memory):
        logger.info("[AgentManager] Building agent crew...")

        self._router = router
        self._memory = memory
        self._tools  = TOOL_REGISTRY

        # Instantiate all three agents with their configured models
        self.planner  = PlannerAgent(
            model_name = AGENT_CONFIG["planner_model"],
            router     = router,
            memory     = memory,
        )
        self.executor = ExecutorAgent(
            model_name = AGENT_CONFIG["executor_model"],
            router     = router,
            memory     = memory,
        )
        self.critic   = CriticAgent(
            model_name = AGENT_CONFIG["critic_model"],
            router     = router,
            memory     = memory,
        )

        # Wire agents into the LangGraph workflow engine
        self.workflow_engine = WorkflowEngine(
            planner  = self.planner,
            executor = self.executor,
            critic   = self.critic,
            tools    = self._tools,
        )

        logger.info("[AgentManager] Crew ready ✅")

    def build_crew(self) -> tuple:
        """
        Returns the three agents as a tuple for direct access.
        Matches the interface described in the spec.

        Returns:
            (PlannerAgent, ExecutorAgent, CriticAgent)
        """
        return self.planner, self.executor, self.critic

    @property
    def tools(self) -> dict:
        return self._tools
