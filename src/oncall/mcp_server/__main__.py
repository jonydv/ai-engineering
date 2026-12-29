import argparse

from oncall.core.settings import Settings
from oncall.environment.store import EnvironmentStore
from oncall.gateway.classifier import build_guard
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.bootstrap import find_incident, runbook_search
from oncall.mcp_server.constants import Transport
from oncall.mcp_server.server import build_server


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(prog="python -m oncall.mcp_server")
    parser.add_argument("--transport", choices=list(Transport), default=Transport.STDIO)
    parser.add_argument("--incident", default=settings.incident_id)
    args = parser.parse_args()

    incident = find_incident(args.incident)
    environment = EnvironmentStore(settings.database_url)
    environment.load(incident)
    server = build_server(
        environment,
        incident.id,
        runbook_search(settings),
        ApprovalSigner(settings.approval_secret.get_secret_value()),
        build_guard(settings),
    )
    server.run(transport=Transport(args.transport).value)


if __name__ == "__main__":
    main()
