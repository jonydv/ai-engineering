from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from oncall.agent.constants import (
    MAX_OBSERVATION_CHARS,
    MAX_REMINDERS,
    REPORT_DESCRIPTION,
    REPORT_TOOL,
    Node,
    StopReason,
)
from oncall.agent.models import AgentLimits, IncidentReport
from oncall.agent.prompts import (
    AGENT_SYSTEM_PROMPT,
    ALERT_TEMPLATE,
    INVALID_REPORT,
    REJECTED,
    REMINDER,
)
from oncall.agent.toolbox import McpToolbox
from oncall.core.constants import ModelAlias, Role
from oncall.core.schemas import Message, ToolCallRequest
from oncall.llm.client import LLMProvider, LLMRequest, ToolDefinition
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.constants import APPROVAL_ARGUMENT, APPROVAL_REQUIRED


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    steps: int
    tokens: int
    cost_usd: float
    reminders: int
    decisions: dict[str, bool]
    tools_used: list[str]
    report: dict[str, Any] | None
    stop_reason: str | None


def initial_state(alert: str) -> AgentState:
    messages = [
        Message(role=Role.SYSTEM, content=AGENT_SYSTEM_PROMPT),
        Message(role=Role.USER, content=ALERT_TEMPLATE.format(alert=alert)),
    ]
    return AgentState(
        messages=[message.model_dump(mode="json") for message in messages],
        steps=0,
        tokens=0,
        cost_usd=0.0,
        reminders=0,
        decisions={},
        tools_used=[],
        report=None,
        stop_reason=None,
    )


def _pending_calls(state: AgentState) -> list[ToolCallRequest]:
    return Message.model_validate(state["messages"][-1]).tool_calls


class IncidentAgent:
    def __init__(
        self,
        llm: LLMProvider,
        toolbox: McpToolbox,
        signer: ApprovalSigner,
        incident_id: str,
        *,
        model: str = ModelAlias.SMALL,
        limits: AgentLimits | None = None,
    ) -> None:
        self.llm = llm
        self.toolbox = toolbox
        self.signer = signer
        self.incident_id = incident_id
        self.model = model
        self.limits = limits or AgentLimits()
        self.tools = [
            *toolbox.definitions(),
            ToolDefinition(
                name=REPORT_TOOL,
                description=REPORT_DESCRIPTION,
                parameters=IncidentReport.model_json_schema(),
            ),
        ]

    def _exhausted(self, state: AgentState) -> StopReason | None:
        if state["steps"] >= self.limits.max_steps:
            return StopReason.MAX_STEPS
        if state["tokens"] >= self.limits.max_tokens:
            return StopReason.MAX_TOKENS
        if state["cost_usd"] >= self.limits.max_cost_usd:
            return StopReason.MAX_COST
        return None

    def _model_node(self, state: AgentState) -> dict[str, Any]:
        if reason := self._exhausted(state):
            return {"stop_reason": reason.value}
        response = self.llm.generate(
            LLMRequest(
                model=self.model,
                messages=[Message.model_validate(m) for m in state["messages"]],
                tools=self.tools,
            )
        )
        reply = Message(
            role=Role.ASSISTANT, content=response.content, tool_calls=response.tool_calls
        )
        messages = [*state["messages"], reply.model_dump(mode="json")]
        update: dict[str, Any] = {
            "messages": messages,
            "steps": state["steps"] + 1,
            "tokens": state["tokens"] + response.prompt_tokens + response.completion_tokens,
            "cost_usd": state["cost_usd"] + response.cost_usd,
        }
        if not response.tool_calls:
            if state["reminders"] >= MAX_REMINDERS:
                update["stop_reason"] = StopReason.NO_TOOL_CALL.value
            else:
                reminder = Message(role=Role.USER, content=REMINDER)
                update["messages"] = [*messages, reminder.model_dump(mode="json")]
                update["reminders"] = state["reminders"] + 1
        return update

    def _after_model(self, state: AgentState) -> str:
        if state["stop_reason"]:
            return END
        calls = _pending_calls(state)
        if not calls:
            return Node.MODEL
        if any(call.name in APPROVAL_REQUIRED for call in calls):
            return Node.APPROVE
        return Node.TOOLS

    def _approve_node(self, state: AgentState) -> dict[str, Any]:
        decisions = dict(state["decisions"])
        for call in _pending_calls(state):
            if call.name in APPROVAL_REQUIRED:
                decisions[call.id] = bool(
                    interrupt({"tool": call.name, "arguments": call.arguments})
                )
        return {"decisions": decisions}

    def _run_tool(self, call: ToolCallRequest, decisions: dict[str, bool]) -> str:
        arguments = {k: v for k, v in call.arguments.items() if k != APPROVAL_ARGUMENT}
        if call.name in APPROVAL_REQUIRED:
            if not decisions.get(call.id):
                return REJECTED
            arguments[APPROVAL_ARGUMENT] = self.signer.sign(
                self.incident_id,
                str(arguments.get("service", "")),
                str(arguments.get("to_version", "")),
            )
        _, output = self.toolbox.call(call.name, arguments)
        return output[:MAX_OBSERVATION_CHARS]

    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        messages = list(state["messages"])
        used = list(state["tools_used"])
        report: dict[str, Any] | None = None
        for call in _pending_calls(state):
            if call.name == REPORT_TOOL:
                try:
                    report = IncidentReport.model_validate(call.arguments).model_dump(mode="json")
                    output = ""
                except ValidationError as error:
                    output = INVALID_REPORT.format(error=error)
            else:
                output = self._run_tool(call, state["decisions"])
                used.append(call.name)
            messages.append(
                Message(role=Role.TOOL, content=output, tool_call_id=call.id).model_dump(
                    mode="json"
                )
            )
        update: dict[str, Any] = {"messages": messages, "tools_used": used}
        if report is not None:
            update.update(report=report, stop_reason=StopReason.REPORTED.value)
        return update

    def _after_tools(self, state: AgentState) -> str:
        return END if state["stop_reason"] else Node.MODEL

    def compile(
        self, checkpointer: BaseCheckpointSaver[str]
    ) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
        graph = StateGraph(AgentState)
        graph.add_node(Node.MODEL, self._model_node)
        graph.add_node(Node.APPROVE, self._approve_node)
        graph.add_node(Node.TOOLS, self._tools_node)
        graph.add_edge(START, Node.MODEL)
        graph.add_conditional_edges(
            Node.MODEL, self._after_model, [Node.MODEL, Node.APPROVE, Node.TOOLS, END]
        )
        graph.add_edge(Node.APPROVE, Node.TOOLS)
        graph.add_conditional_edges(Node.TOOLS, self._after_tools, [Node.MODEL, END])
        return graph.compile(checkpointer=checkpointer)
