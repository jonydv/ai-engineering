from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from oncall.agent.constants import RECURSION_PER_STEP
from oncall.agent.graph import AgentState, IncidentAgent, initial_state

Approver = Callable[[dict[str, Any]], bool]
INTERRUPT_KEY = "__interrupt__"


class Progress(NamedTuple):
    state: AgentState
    pending: dict[str, Any] | None


class NothingToApproveError(LookupError):
    pass


def _config(agent: IncidentAgent, thread_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": agent.limits.max_steps * RECURSION_PER_STEP + RECURSION_PER_STEP,
    }


def _advance(
    agent: IncidentAgent,
    checkpointer: BaseCheckpointSaver[str],
    thread_id: str,
    graph_input: AgentState | Command[Any],
) -> Progress:
    graph = agent.compile(checkpointer)
    config = _config(agent, thread_id)
    result = graph.invoke(graph_input, config)
    pending = result.get(INTERRUPT_KEY)
    state = cast(AgentState, graph.get_state(config).values)
    return Progress(state=state, pending=pending[0].value if pending else None)


def start(
    agent: IncidentAgent, alert: str, checkpointer: BaseCheckpointSaver[str], thread_id: str
) -> Progress:
    return _advance(agent, checkpointer, thread_id, initial_state(alert))


def resume(
    agent: IncidentAgent,
    approved: bool,
    checkpointer: BaseCheckpointSaver[str],
    thread_id: str,
) -> Progress:
    if not agent.compile(checkpointer).get_state(_config(agent, thread_id)).next:
        raise NothingToApproveError(thread_id)
    return _advance(agent, checkpointer, thread_id, Command(resume=approved))


def investigate(
    agent: IncidentAgent,
    alert: str,
    approve: Approver,
    checkpointer: BaseCheckpointSaver[str],
    thread_id: str,
) -> AgentState:
    progress = start(agent, alert, checkpointer, thread_id)
    while progress.pending is not None:
        progress = resume(agent, approve(progress.pending), checkpointer, thread_id)
    return progress.state
