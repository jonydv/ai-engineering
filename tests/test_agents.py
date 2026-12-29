from oncall.agent.multi_agent import IncidentOrchestrator
from oncall.core.telemetry import TraceRecorder
from oncall.mcp_server.server import OpsMCPClient, OpsMCPServer


def test_mcp_handshake_and_security_boundaries():
    server = OpsMCPServer()
    client = OpsMCPClient(server)
    init = client.connect()
    assert init["serverInfo"]["name"] == "enterprise-ops-mcp"
    assert len(client.tools) == 3

    trav = client.call_tool("files.read_log", {"filename": "../../etc/passwd"})
    assert not trav.ok

    mut = client.call_tool("db.query_metrics", {"sql": "DROP TABLE service_metrics"})
    assert not mut.ok

    bad = client.call_tool("api.service_status", {"wrong_field": "payments-api"})
    assert not bad.ok


def test_multi_agent_incident_investigation():
    server = OpsMCPServer()
    client = OpsMCPClient(server)
    client.connect()
    tracer = TraceRecorder()
    trace = tracer.new_trace()
    report = IncidentOrchestrator(client).investigate(
        "Investigate payments-api outage", trace=trace
    )
    assert report.review_passed is True
    assert "v2.4.0" in report.recommended_action
    assert len(report.worker_traces) == 3
    assert trace.summary()["span_count"] >= 6
