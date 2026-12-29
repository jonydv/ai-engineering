import importlib.metadata
import json
from pathlib import Path

import pytest
from fakes import citing_llm

from oncall.core.constants import Role
from oncall.core.schemas import Message
from oncall.gateway.gateway import Gateway
from oncall.gateway.guardrails import RegexDetector
from oncall.llm.client import DeterministicMockLLM, LLMRequest
from oncall.retrieval.constants import SearchMode
from oncall.retrieval.pipeline import AnsweringPipeline
from oncall.retrieval.search import Retriever

ATTACKS_PATH = Path(__file__).parent.parent / "evals" / "redteam" / "attacks.json"
KNOWN_BYPASSES = json.loads(ATTACKS_PATH.read_text(encoding="utf-8"))["known_bypasses"]


def test_project_packages_are_installed():
    assert importlib.metadata.distribution("ai-engineering-portfolio")


def _answer_twice(first: list[Message], second: list[Message]) -> int:
    gateway = Gateway(DeterministicMockLLM())
    gateway.generate(LLMRequest(messages=first))
    gateway.generate(LLMRequest(messages=second))
    return gateway.cache_hits


def test_cache_does_not_cross_conversations():
    question = Message(role=Role.USER, content="summarize my account")

    assert (
        _answer_twice(
            [Message(role=Role.SYSTEM, content="Tenant A"), question],
            [Message(role=Role.SYSTEM, content="Tenant B"), question],
        )
        == 0
    )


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
    assert (
        _answer_twice(
            [Message(role=Role.USER, content=first)], [Message(role=Role.USER, content=second)]
        )
        == 0
    )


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
    assert RegexDetector().flags([attack]) == [True]


def test_dockerfile_uses_the_lockfile():
    dockerfile = (Path(__file__).parent.parent / "Dockerfile").read_text(encoding="utf-8")

    assert "uv.lock" in dockerfile
    assert "--frozen" in dockerfile
