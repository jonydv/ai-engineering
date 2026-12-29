from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from oncall.agent.constants import RECURSION_PER_STEP
from oncall.agent.graph import AgentState, IncidentAgent, initial_state

Approver = Callable[[dict[str, Any]], bool]
INTERRUPT_KEY = "__interrupt__"


def investigate(
    agent: IncidentAgent,
    alert: str,
    approve: Approver,
    checkpointer: BaseCheckpointSaver[str],
    thread_id: str,
) -> AgentState:
    graph = agent.compile(checkpointer)
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": agent.limits.max_steps * RECURSION_PER_STEP + RECURSION_PER_STEP,
    }
    result = graph.invoke(initial_state(alert), config)
    while pending := result.get(INTERRUPT_KEY):
        result = graph.invoke(Command(resume=approve(pending[0].value)), config)
    return cast(AgentState, graph.get_state(config).values)
