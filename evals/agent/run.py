import argparse
import json
import secrets
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from openai import APIError

from oncall.agent.graph import AgentState, IncidentAgent
from oncall.agent.runner import investigate
from oncall.agent.toolbox import open_toolbox
from oncall.core.constants import ENCODING, ModelAlias
from oncall.core.settings import Settings
from oncall.environment.scenarios import generate_incidents
from oncall.environment.store import EnvironmentStore
from oncall.evaluation.cache import CacheMissError, CachingLLM
from oncall.evaluation.trajectories import TrajectoryRecord, score, summarize_trajectories
from oncall.llm.client import OpenAICompatibleLLM
from oncall.mcp_server.approval import ApprovalSigner
from oncall.mcp_server.bootstrap import runbook_search
from oncall.mcp_server.server import build_server

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
EVAL_SCHEMA = "environment_eval"
MIN_INTERVAL_S = 3.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=ModelAlias.SMALL)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()

    settings = Settings()
    live = OpenAICompatibleLLM(settings, allow_fallback=False, max_retries=4)
    model = live.resolve_model(args.model)
    llm = CachingLLM(None if args.cached_only else live, CACHE_DIR, MIN_INTERVAL_S)
    environment = EnvironmentStore(settings.database_url, EVAL_SCHEMA)
    search = runbook_search(settings)
    signer = ApprovalSigner(secrets.token_hex())
    incidents = generate_incidents()[: args.limit]

    records: list[TrajectoryRecord] = []
    for incident in incidents:
        environment.load(incident)
        approved: list[dict[str, Any]] = []

        def approve(request: dict[str, Any], log: list[dict[str, Any]] = approved) -> bool:
            log.append(request)
            return True

        server = build_server(environment, incident.id, search, signer)
        state: AgentState | None = None
        stopped = ""
        with open_toolbox(server) as toolbox:
            agent = IncidentAgent(llm, toolbox, signer, incident.id, model=model)
            try:
                state = investigate(agent, incident.alert, approve, InMemorySaver(), incident.id)
            except (APIError, CacheMissError) as error:
                stopped = type(error).__name__
        if state is None:
            print(f"stopped at {incident.id}: {stopped}. Run again to continue from the cache.")
            break
        record = score(incident, state, approved, environment.rollbacks(incident.id))
        records.append(record)
        print(f"{incident.id:<36}resolved={record.resolved} steps={record.steps}")

    if not records:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    name = model.replace("/", "_").replace(":", "_")
    (RESULTS_DIR / f"{name}.jsonl").write_text(
        "".join(record.model_dump_json() + "\n" for record in records), encoding=ENCODING
    )
    summary = summarize_trajectories(records, incidents[: len(records)]).model_dump()
    print(json.dumps({"model": model, "of": len(incidents), **summary}, indent=2))
    environment.close()


if __name__ == "__main__":
    main()
