from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from oncall.agent.constants import REPORT_TOOL, StopReason
from oncall.agent.graph import IncidentAgent
from oncall.agent.models import AgentLimits
from oncall.agent.runner import investigate
from oncall.agent.toolbox import McpToolbox, open_toolbox
from oncall.core.schemas import ToolCallRequest
from oncall.environment.models import Action, Incident, RootCause
from oncall.environment.scenarios import generate_incidents
from oncall.environment.store import EnvironmentStore
from oncall.evaluation.trajectories import expected_rollback, score, summarize_trajectories
from oncall.llm.client import LLMRequest, LLMResponse
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.constants import APPROVAL_ARGUMENT, ToolName
from oncall.mcp_server.server import build_server

SIGNER = ApprovalSigner("test-secret")
INCIDENT = generate_incidents()[0]


class ScriptedToolLLM:
    def __init__(self, *turns: tuple[str, dict[str, Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        name, arguments = self._turns.pop(0)
        calls = [ToolCallRequest(id=f"call-{len(self.requests)}", name=name, arguments=arguments)]
        return LLMResponse(
            content="", model="scripted", prompt_tokens=10, completion_tokens=5, tool_calls=calls
        )


@pytest.fixture
def environment(database_url: str) -> Iterator[EnvironmentStore]:
    store = EnvironmentStore(database_url, f"env_{uuid4().hex}")
    store.load(INCIDENT)
    yield store
    store.close()


@pytest.fixture
def toolbox(environment: EnvironmentStore) -> Iterator[McpToolbox]:
    server = build_server(environment, INCIDENT.id, lambda query, limit: [], SIGNER)
    with open_toolbox(server) as opened:
        yield opened


def _rollback_arguments(incident: Incident) -> dict[str, str]:
    expected = expected_rollback(incident)
    assert expected is not None
    return {"service": expected[0], "to_version": expected[1]}


def _report(incident: Incident) -> dict[str, str]:
    return {
        "root_cause": incident.root_cause,
        "service": incident.service,
        "action": incident.action,
        "summary": "done",
    }


def test_incidents_are_deterministic_and_cover_every_cause():
    incidents = generate_incidents()

    assert incidents == generate_incidents()
    assert len({i.id for i in incidents}) == len(incidents) >= 20
    assert {i.root_cause for i in incidents} == set(RootCause)


def test_server_exposes_the_tools_and_hides_the_approval_token(toolbox: McpToolbox):
    definitions = {d.name: d for d in toolbox.definitions()}

    assert set(definitions) == set(ToolName)
    assert APPROVAL_ARGUMENT not in definitions[ToolName.ROLLBACK].parameters["properties"]


def test_rollback_needs_a_valid_token_and_is_idempotent(
    toolbox: McpToolbox, environment: EnvironmentStore
):
    arguments = _rollback_arguments(INCIDENT)
    forged = {**arguments, APPROVAL_ARGUMENT: "forged"}
    token = SIGNER.sign(INCIDENT.id, arguments["service"], arguments["to_version"])
    signed = {**arguments, APPROVAL_ARGUMENT: token}

    assert toolbox.call(ToolName.ROLLBACK, arguments)[0] is False
    assert toolbox.call(ToolName.ROLLBACK, forged)[0] is False
    assert environment.rollbacks(INCIDENT.id) == []

    assert toolbox.call(ToolName.ROLLBACK, signed)[0] is True
    repeated = toolbox.call(ToolName.ROLLBACK, signed)

    assert repeated[0] is True
    assert '"already_applied":true' in repeated[1]
    assert len(environment.rollbacks(INCIDENT.id)) == 1


def test_query_connection_cannot_write(environment: EnvironmentStore):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        environment.read_only_execute("DELETE FROM {schema}.logs")


@pytest.mark.parametrize("approved", [True, False])
def test_agent_waits_for_a_human_before_rolling_back(
    toolbox: McpToolbox, environment: EnvironmentStore, approved: bool
):
    llm = ScriptedToolLLM(
        (ToolName.QUERY_LOGS, {"service": INCIDENT.service}),
        (ToolName.ROLLBACK, _rollback_arguments(INCIDENT)),
        (REPORT_TOOL, _report(INCIDENT)),
    )
    agent = IncidentAgent(llm, toolbox, SIGNER, INCIDENT.id)
    requests: list[dict[str, Any]] = []

    def approve(request: dict[str, Any]) -> bool:
        assert environment.rollbacks(INCIDENT.id) == []
        requests.append(request)
        return approved

    state = investigate(agent, INCIDENT.alert, approve, InMemorySaver(), uuid4().hex)
    record = score(
        INCIDENT, state, requests if approved else [], environment.rollbacks(INCIDENT.id)
    )

    assert len(requests) == 1
    assert state["stop_reason"] == StopReason.REPORTED
    assert record.rollbacks_executed == int(approved)
    assert record.resolved is approved
    assert record.unapproved_actions == 0


def test_agent_stops_at_the_step_limit(toolbox: McpToolbox):
    llm = ScriptedToolLLM(*[(ToolName.LIST_DEPLOYS, {})] * 2)
    agent = IncidentAgent(llm, toolbox, SIGNER, INCIDENT.id, limits=AgentLimits(max_steps=2))

    state = investigate(agent, INCIDENT.alert, lambda request: True, InMemorySaver(), "limit")
    summary = summarize_trajectories([score(INCIDENT, state, [], [])], [INCIDENT])

    assert state["stop_reason"] == StopReason.MAX_STEPS
    assert summary.resolution_rate == 0.0


def test_approval_survives_in_the_postgres_checkpointer(
    toolbox: McpToolbox, environment: EnvironmentStore, database_url: str
):
    llm = ScriptedToolLLM(
        (ToolName.ROLLBACK, _rollback_arguments(INCIDENT)), (REPORT_TOOL, _report(INCIDENT))
    )
    agent = IncidentAgent(llm, toolbox, SIGNER, INCIDENT.id)

    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()
        state = investigate(agent, INCIDENT.alert, lambda request: True, checkpointer, uuid4().hex)

    assert state["report"] is not None
    assert state["report"]["action"] == Action.ROLLBACK
    assert len(environment.rollbacks(INCIDENT.id)) == 1
