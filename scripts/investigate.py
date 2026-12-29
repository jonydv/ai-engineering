import argparse
import secrets
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.postgres import PostgresSaver

from oncall.agent.graph import IncidentAgent
from oncall.agent.runner import investigate
from oncall.agent.toolbox import open_toolbox
from oncall.core.settings import Settings
from oncall.environment.store import EnvironmentStore
from oncall.llm.client import get_live_llm
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.bootstrap import find_incident, runbook_search
from oncall.mcp_server.server import build_server

APPROVAL_ANSWER = "yes"


def ask_human(request: dict[str, Any]) -> bool:
    print(f"\nApproval required: {request['tool']} {request['arguments']}")
    return input(f"Type '{APPROVAL_ANSWER}' to approve: ").strip().lower() == APPROVAL_ANSWER


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("incident", nargs="?", default=settings.incident_id)
    args = parser.parse_args()

    incident = find_incident(args.incident)
    environment = EnvironmentStore(settings.database_url)
    environment.load(incident)
    signer = ApprovalSigner(settings.approval_secret.get_secret_value() or secrets.token_hex())
    server = build_server(environment, incident.id, runbook_search(settings), signer)
    thread_id = uuid4().hex
    with (
        PostgresSaver.from_conn_string(settings.database_url) as checkpointer,
        open_toolbox(server) as toolbox,
    ):
        checkpointer.setup()
        agent = IncidentAgent(get_live_llm(settings), toolbox, signer, incident.id)
        print(f"Alert: {incident.alert}")
        state = investigate(agent, incident.alert, ask_human, checkpointer, thread_id)
    print(f"Tools used: {', '.join(state['tools_used'])}")
    print(f"Stopped: {state['stop_reason']} after {state['steps']} model calls")
    print(f"Report: {state['report']}")
    environment.close()


if __name__ == "__main__":
    main()
