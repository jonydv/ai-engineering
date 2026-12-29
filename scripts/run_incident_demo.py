from __future__ import annotations

from oncall.agent.multi_agent import IncidentOrchestrator
from oncall.core.telemetry import TraceRecorder
from oncall.mcp_server.server import OpsMCPClient, OpsMCPServer


def main() -> None:
    server = OpsMCPServer()
    client = OpsMCPClient(server)
    init = client.connect()
    print(f"Connected to MCP server: {init['serverInfo']['name']} ({len(client.tools)} tools)")

    tracer = TraceRecorder()
    trace = tracer.new_trace()
    orchestrator = IncidentOrchestrator(client)
    report = orchestrator.investigate("Investigate payments-api ERR_PAY_502 spike", trace=trace)

    print("\n--- Incident Investigation Report ---")
    print(f"Logs       : {report.log_findings}")
    print(f"Metrics    : {report.metrics_findings}")
    print(f"Deployment : {report.deployment_status}")
    print(f"Action     : {report.recommended_action}")
    print(f"Review OK  : {report.review_passed} ({'; '.join(report.review_notes)})")
    print("\n" + trace.format_waterfall())


if __name__ == "__main__":
    main()
