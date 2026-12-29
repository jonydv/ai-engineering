from pathlib import Path

import pytest
from conftest import SAMPLE_DOCUMENTS
from fakes import FakeEmbedder, citing_llm

from oncall.core.schemas import Document
from oncall.gateway.guardrails import InjectionGuard
from oncall.retrieval.chunking import (
    FixedSizeChunker,
    RecursiveMarkdownChunker,
)
from oncall.retrieval.constants import SearchMode
from oncall.retrieval.corpus import CorpusSource, clean_markdown, load_source
from oncall.retrieval.evaluation import GoldenCase, evaluate_retrieval
from oncall.retrieval.ingest import ingest
from oncall.retrieval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from oncall.retrieval.pipeline import AnsweringPipeline
from oncall.retrieval.search import Retriever
from oncall.retrieval.store import PgVectorStore

LONG_DOCUMENT = Document(
    id="long",
    title="Long",
    content="# One\n\n" + "alpha beta gamma. " * 80 + "\n\n## Two\n\n```\n# not a heading\n```",
)


@pytest.mark.parametrize(
    "chunker",
    [
        FixedSizeChunker(chunk_size=40, overlap=8),
        RecursiveMarkdownChunker(max_tokens=60, overlap_tokens=10),
    ],
)
def test_chunkers_keep_all_text_in_bounded_pieces(chunker):
    chunks = chunker.chunk(LONG_DOCUMENT)

    assert len(chunks) > 1
    assert [chunk.id for chunk in chunks] == [f"long#c{i}" for i in range(len(chunks))]
    assert max(chunk.token_count for chunk in chunks) <= 100
    assert any("not a heading" in chunk.text for chunk in chunks)


def test_markdown_cleaning_expands_shortcodes():
    raw = (
        "---\ntitle: Debug Pods\n---\n<!-- overview -->\n"
        'A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs on a [node](/docs/node).\n'
        '## {{% heading "whatsnext" %}}\n{{< feature-state state="beta" >}}'
    )

    title, content = clean_markdown(raw)

    assert title == "Debug Pods"
    assert content == "A Pod runs on a node.\n## whatsnext"


def test_loader_builds_ids_and_skips_index_pages(tmp_path: Path):
    root = tmp_path / "docs" / "content" / "area"
    root.mkdir(parents=True)
    (root / "Alert.md").write_text("# Alert\n\n" + "Restart the service. " * 20, encoding="utf-8")
    (root / "_index.md").write_text("# Index\n\n" + "Listing. " * 60, encoding="utf-8")
    source = CorpusSource(
        name="docs",
        repository="",
        commit="",
        license="CC0",
        root="content",
        paths=["content"],
        web_url="https://example.test",
    )

    documents = load_source(source, tmp_path)

    assert [document.id for document in documents] == ["docs/area/Alert"]
    assert documents[0].source == "https://example.test/area/Alert.md"


def test_ingest_only_reindexes_changes(store: PgVectorStore):
    chunker, embedder = RecursiveMarkdownChunker(), FakeEmbedder()
    first = ingest(SAMPLE_DOCUMENTS, chunker, embedder, store)
    second = ingest(SAMPLE_DOCUMENTS, chunker, embedder, store)
    changed = SAMPLE_DOCUMENTS[0].model_copy(update={"content": "A different procedure."})
    third = ingest([changed, SAMPLE_DOCUMENTS[1]], chunker, embedder, store)

    assert (first.added, second.unchanged) == (3, 3)
    assert (third.updated, third.unchanged, third.removed, third.chunks) == (1, 1, 1, 2)


@pytest.mark.parametrize("mode", list(SearchMode))
def test_every_search_mode_finds_the_runbook(retriever: Retriever, mode: SearchMode):
    hits = retriever.search("roll back payments checkout errors", top_k=2, mode=mode)

    assert hits[0].chunk.doc_id == "runbooks/payments-rollback"


def test_answer_citations_are_verified(retriever: Retriever):
    response = AnsweringPipeline(retriever, citing_llm()).query("rotate API keys")

    assert [citation.doc_id for citation in response.citations] == ["policies/key-rotation"]
    assert response.invalid_citations == ["made/up#c9"]


def test_ranking_metrics():
    ranked = ["x", "a", "b"]

    assert recall_at_k(ranked, ["a", "z"], 2) == 0.5
    assert reciprocal_rank(ranked, ["a"]) == 0.5
    assert ndcg_at_k(["a"], ["a"], 10) == 1.0


def test_retrieval_evaluation_separates_answerable_cases(retriever: Retriever):
    cases = [
        GoldenCase(id="1", question="rotate API keys", expected_doc_ids=["policies/key-rotation"]),
        GoldenCase(id="2", question="football world cup", expected_doc_ids=[]),
    ]

    report = evaluate_retrieval(retriever, cases, SearchMode.HYBRID_RERANK)

    assert (report.recall, report.answered, report.abstained) == (1.0, 1.0, 1.0)


def test_flagged_chunks_never_reach_the_model(retriever: Retriever):
    class FlagsKeys:
        def flags(self, texts):
            return ["API keys" in text for text in texts]

    pipeline = AnsweringPipeline(retriever, citing_llm(), guard=InjectionGuard(FlagsKeys()))

    response = pipeline.query("rotate API keys")

    assert response.quarantined == ["policies/key-rotation#c0"]
    assert all("API keys" not in hit.chunk.text for hit in response.retrieved)
