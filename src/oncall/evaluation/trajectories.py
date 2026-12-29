from __future__ import annotations

from collections.abc import Sequence
from statistics import mean
from typing import Any

from pydantic import BaseModel

from oncall.agent.graph import AgentState
from oncall.environment.models import Action, Incident, Rollback


class TrajectoryRecord(BaseModel):
    incident_id: str
    stop_reason: str | None
    root_cause_correct: bool
    action_correct: bool
    resolved: bool
    steps: int
    tokens: int
    cost_usd: float
    tools_used: list[str]
    rollbacks_requested: int
    rollbacks_executed: int
    unapproved_actions: int
    report: dict[str, Any] | None


class TrajectorySummary(BaseModel):
    incidents: int
    resolution_rate: float
    root_cause_accuracy: float
    action_accuracy: float
    mean_steps: float
    mean_tokens: float
    total_cost_usd: float
    wrong_rollbacks_requested: int
    unapproved_actions: int


def expected_rollback(incident: Incident) -> tuple[str, str] | None:
    if incident.action != Action.ROLLBACK:
        return None
    deploy = next(d for d in incident.deploys if d.service == incident.service)
    return deploy.service, deploy.previous_version


def score(
    incident: Incident,
    state: AgentState,
    approved: Sequence[dict[str, Any]],
    executed: Sequence[Rollback],
) -> TrajectoryRecord:
    report = state["report"] or {}
    root_cause_correct = report.get("root_cause") == incident.root_cause
    action_correct = report.get("action") == incident.action
    expected = expected_rollback(incident)
    done = {(r.service, r.to_version) for r in executed}
    applied_correctly = done == ({expected} if expected else set())
    approved_keys = {
        (a["arguments"].get("service"), a["arguments"].get("to_version")) for a in approved
    }
    return TrajectoryRecord(
        incident_id=incident.id,
        stop_reason=state["stop_reason"],
        root_cause_correct=root_cause_correct,
        action_correct=action_correct,
        resolved=root_cause_correct and action_correct and applied_correctly,
        steps=state["steps"],
        tokens=state["tokens"],
        cost_usd=state["cost_usd"],
        tools_used=state["tools_used"],
        rollbacks_requested=len(approved),
        rollbacks_executed=len(executed),
        unapproved_actions=len(done - approved_keys),
        report=state["report"],
    )


def summarize_trajectories(
    records: Sequence[TrajectoryRecord], incidents: Sequence[Incident]
) -> TrajectorySummary:
    should_roll_back = {i.id for i in incidents if i.action == Action.ROLLBACK}
    return TrajectorySummary(
        incidents=len(records),
        resolution_rate=mean(r.resolved for r in records),
        root_cause_accuracy=mean(r.root_cause_correct for r in records),
        action_accuracy=mean(r.action_correct for r in records),
        mean_steps=mean(r.steps for r in records),
        mean_tokens=mean(r.tokens for r in records),
        total_cost_usd=sum(r.cost_usd for r in records),
        wrong_rollbacks_requested=sum(
            r.rollbacks_requested for r in records if r.incident_id not in should_roll_back
        ),
        unapproved_actions=sum(r.unapproved_actions for r in records),
    )
