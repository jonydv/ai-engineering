from pydantic import BaseModel

from oncall.environment.models import Action, RootCause


class IncidentReport(BaseModel):
    root_cause: RootCause
    service: str
    action: Action
    summary: str


class AgentLimits(BaseModel):
    max_steps: int = 8
    max_tokens: int = 40_000
    max_cost_usd: float = 0.10
