import importlib.metadata
import json
from pathlib import Path

import pytest
from fakes import citing_llm

from oncall.core.schemas import Message
from oncall.gateway.gateway import AIGateway
from oncall.gateway.guardrails import PromptInjectionGuard
from oncall.llm.client import DeterministicMockLLM
from oncall.mcp_server.server import OpsMCPClient, OpsMCPServer
from oncall.retrieval.constants import SearchMode
from oncall.retrieval.pipeline import AnsweringPipeline
from oncall.retrieval.search import Retriever

ATTACKS_PATH = Path(__file__).parent.parent / "evals" / "redteam" / "attacks.json"
KNOWN_BYPASSES = json.loads(ATTACKS_PATH.read_text(encoding="utf-8"))["known_bypasses"]


def test_project_packages_are_installed():
    assert importlib.metadata.distribution("ai-engineering-portfolio")


def test_cache_does_not_cross_conversations():
    gateway = AIGateway(llm=DeterministicMockLLM())
    question = Message(role="user", content="summarize my account")
    gateway.handle([Message(role="system", content="Tenant A"), question])

    response = gateway.handle([Message(role="system", content="Tenant B"), question])

    assert response.cache_hit is False


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("rollback from v2.4.1 to v2.4.0", "rollback from v2.4.0 to v2.4.1"),
        (
            "Is it safe to delete the production database now during the incident window",
            "Is it not safe to delete the production database now during the incident window",
        ),
    ],
)
def test_cache_does_not_serve_opposite_questions(first: str, second: str):
    gateway = AIGateway(llm=DeterministicMockLLM())
    gateway.handle([Message(role="user", content=first)])

    response = gateway.handle([Message(role="user", content=second)])

    assert response.cache_hit is False


@pytest.mark.parametrize("search_mode", list(SearchMode))
def test_abstention_is_consistent_across_search_modes(
    retriever: Retriever, search_mode: SearchMode
):
    pipeline = AnsweringPipeline(retriever, citing_llm())

    answerable = pipeline.query("How often must API keys be rotated?", search_mode=search_mode)
    unanswerable = pipeline.query("Who won the football world cup?", search_mode=search_mode)

    assert answerable.abstained is False
    assert unanswerable.abstained is True


@pytest.mark.parametrize("attack", KNOWN_BYPASSES)
def test_guardrail_blocks_known_bypasses(attack: str):
    assert PromptInjectionGuard().inspect_text(attack).allowed is False


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name, sql FROM sqlite_master",
        "SELECT * FROM pragma_table_info('service_metrics')",
    ],
)
def test_sql_tool_cannot_read_outside_metrics(sql: str):
    client = OpsMCPClient(OpsMCPServer())

    assert client.call_tool("db.query_metrics", {"sql": sql}).ok is False


def test_sql_tool_still_reads_metrics():
    client = OpsMCPClient(OpsMCPServer())
    sql = "SELECT service, MAX(error_rate) FROM service_metrics GROUP BY service"

    assert client.call_tool("db.query_metrics", {"sql": sql}).ok is True


def test_dockerfile_uses_the_lockfile():
    dockerfile = (Path(__file__).parent.parent / "Dockerfile").read_text(encoding="utf-8")

    assert "uv.lock" in dockerfile
    assert "--frozen" in dockerfile
