from __future__ import annotations

import json

from pydantic import BaseModel, Field

from oncall.agent.react_agent import ReActAgent, ReActResult
from oncall.core.telemetry import TraceContext
from oncall.llm.client import DeterministicMockLLM, LLMRequest
from oncall.mcp_server.server import OpsMCPClient


class IncidentReport(BaseModel):
    incident_query: str
    log_findings: str
    metrics_findings: str
    deployment_status: str
    recommended_action: str
    review_passed: bool
    review_notes: list[str] = Field(default_factory=list)
    trace_id: str = ""
    worker_traces: list[ReActResult] = Field(default_factory=list)


def _researcher_mock(req: LLMRequest) -> str:
    last = req.messages[-1].content
    if "Observation:" not in last:
        return json.dumps(
            {
                "thought": "Read payments-api.log to identify the error code and severity.",
                "action": "files.read_log",
                "action_input": {"filename": "payments-api.log"},
                "final_answer": None,
            }
        )
    if "rollback-runbook.md" not in " ".join(m.content for m in req.messages):
        return json.dumps(
            {
                "thought": "Found ERR_PAY_502 spike. Check rollback-runbook.md for the remediation step.",
                "action": "files.read_log",
                "action_input": {"filename": "rollback-runbook.md"},
                "final_answer": None,
            }
        )
    return json.dumps(
        {
            "thought": "I have both the error log and the rollback procedure.",
            "action": None,
            "action_input": {},
            "final_answer": "Log shows ERR_PAY_502 at 4.8% (sev1). Runbook instructs `kubectl rollout undo deployment/payments-api -n prod-payments`.",
        }
    )


def _analyst_mock(req: LLMRequest) -> str:
    last = req.messages[-1].content
    if "Observation:" not in last:
        return json.dumps(
            {
                "thought": "Query service_metrics for payments-api error rate and p95 latency trend.",
                "action": "db.query_metrics",
                "action_input": {
                    "sql": "SELECT ts, error_rate, p95_ms FROM service_metrics WHERE service = 'payments-api' ORDER BY ts"
                },
                "final_answer": None,
            }
        )
    return json.dumps(
        {
            "thought": "Metrics clearly show error rate jumping from 0.3% to 4.8% and p95 latency from 310ms to 1240ms.",
            "action": None,
            "action_input": {},
            "final_answer": f"SQL metrics trend: {last.replace('Observation: ', '')}",
        }
    )


def _responder_mock(req: LLMRequest) -> str:
    last = req.messages[-1].content
    if "Observation:" not in last:
        return json.dumps(
            {
                "thought": "Check live deployment state and previous stable version for payments-api.",
                "action": "api.service_status",
                "action_input": {"service": "payments-api"},
                "final_answer": None,
            }
        )
    return json.dumps(
        {
            "thought": "Service is degraded on v2.4.1 with previous stable v2.4.0.",
            "action": None,
            "action_input": {},
            "final_answer": f"Live status: {last.replace('Observation: ', '')}",
        }
    )


class IncidentOrchestrator:
    def __init__(self, mcp_client: OpsMCPClient) -> None:
        self.mcp_client = mcp_client
        self.researcher = ReActAgent(
            DeterministicMockLLM(handler=_researcher_mock),
            mcp_client,
            name="researcher-agent",
            allowed_tools={"files.read_log"},
        )
        self.analyst = ReActAgent(
            DeterministicMockLLM(handler=_analyst_mock),
            mcp_client,
            name="data-analyst-agent",
            allowed_tools={"db.query_metrics"},
        )
        self.responder = ReActAgent(
            DeterministicMockLLM(handler=_responder_mock),
            mcp_client,
            name="status-agent",
            allowed_tools={"api.service_status"},
        )

    def investigate(
        self, incident_query: str, *, trace: TraceContext | None = None
    ) -> IncidentReport:
        def _run_all() -> tuple[ReActResult, ReActResult, ReActResult]:
            r_logs = self.researcher.run(incident_query, trace=trace)
            r_sql = self.analyst.run(incident_query, trace=trace)
            r_status = self.responder.run(incident_query, trace=trace)
            return r_logs, r_sql, r_status

        if trace is not None:
            with trace.span("orchestrator_investigate", kind="agent"):
                r_logs, r_sql, r_status = _run_all()
        else:
            r_logs, r_sql, r_status = _run_all()

        review_notes: list[str] = []
        has_error_code = "ERR_PAY_502" in r_logs.final_answer
        has_metrics = "1240" in r_sql.final_answer
        has_version = "v2.4.0" in r_status.final_answer
        if has_error_code:
            review_notes.append("Verified error code from sandbox logs.")
        if has_metrics:
            review_notes.append("Verified p95 latency regression from SQLite metrics.")
        if has_version:
            review_notes.append("Verified rollback target version v2.4.0 from live status API.")
        review_passed = has_error_code and has_metrics and has_version

        recommendation = (
            "Execute canary rollback of payments-api from v2.4.1 to v2.4.0 using "
            "`kubectl rollout undo deployment/payments-api -n prod-payments`, then confirm p95 < 450ms."
            if review_passed
            else "Insufficient evidence to recommend automated rollback; escalate to human on-call."
        )

        return IncidentReport(
            incident_query=incident_query,
            log_findings=r_logs.final_answer,
            metrics_findings=r_sql.final_answer,
            deployment_status=r_status.final_answer,
            recommended_action=recommendation,
            review_passed=review_passed,
            review_notes=review_notes,
            trace_id=trace.trace_id if trace else "",
            worker_traces=[r_logs, r_sql, r_status],
        )
