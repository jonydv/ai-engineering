from oncall.core.schemas import ScoredChunk
from oncall.core.settings import Settings
from oncall.environment.models import Incident
from oncall.environment.scenarios import generate_incidents
from oncall.mcp_server.server import RunbookSearch
from oncall.retrieval.factory import build_retriever


def find_incident(incident_id: str) -> Incident:
    incidents = {incident.id: incident for incident in generate_incidents()}
    if incident_id not in incidents:
        raise SystemExit(f"Unknown incident {incident_id!r}. Choose from: {', '.join(incidents)}")
    return incidents[incident_id]


def runbook_search(settings: Settings) -> RunbookSearch:
    retriever = build_retriever(settings)

    def search(query: str, limit: int) -> list[ScoredChunk]:
        return retriever.search(query, top_k=limit)

    return search
