from pathlib import Path

import numpy as np
from enterprise_rag.chunking import FixedSizeChunker, RecursiveMarkdownChunker, SemanticChunker
from enterprise_rag.corpus import load_sample_enterprise_corpus
from enterprise_rag.embeddings import LocalHashEmbeddingProvider, cosine_similarity_matrix
from enterprise_rag.evaluation import evaluate_pipeline, load_golden_cases
from enterprise_rag.pipeline import EnterpriseRAGPipeline
from enterprise_rag.retrieval import reciprocal_rank_fusion
from enterprise_rag.vector_indexes import FlatIndex, HNSWIndex, IVFIndex, PQIndex


def test_embeddings_semantic_similarity():
    embedder = LocalHashEmbeddingProvider(dimension=128)
    vecs = embedder.embed(
        [
            "rollback payment deployment after outage",
            "revert checkout release during incident",
            "cafeteria salad menu friday lunch",
        ]
    )
    sims = cosine_similarity_matrix(vecs, vecs)
    assert sims[0, 1] > sims[0, 2]


def test_all_three_chunking_strategies():
    docs = load_sample_enterprise_corpus()
    embedder = LocalHashEmbeddingProvider()
    for chunker in (
        FixedSizeChunker(chunk_size=35, overlap=8),
        RecursiveMarkdownChunker(max_tokens=60, overlap_tokens=10),
        SemanticChunker(embedder=embedder, similarity_threshold=0.3, max_tokens=80),
    ):
        chunks = chunker.chunk(docs[0])
        assert len(chunks) >= 1
        assert all(c.doc_id == docs[0].id for c in chunks)


def test_vector_indexes_return_top_k():
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(120, 64)).astype(np.float32)
    q = vecs[10]
    for idx in (
        FlatIndex(),
        HNSWIndex(max_neighbors=8, ef_search=24),
        IVFIndex(nlist=8, nprobe=8),
        PQIndex(m=8, nsub=8),
    ):
        idx.build(vecs)
        ids, scores = idx.search(q, k=5)
        assert len(ids) == 5
        assert len(scores) == 5
        assert idx.memory_bytes() > 0


def test_rrf_combines_lists_and_rag_eval_passes():
    docs = load_sample_enterprise_corpus()
    pipeline = EnterpriseRAGPipeline(docs, chunking_strategy="recursive")
    bm25_hits = pipeline.retriever.bm25.retrieve("ERR_PAY_502 rollback", top_k=3)
    dense_hits = pipeline.retriever.dense.retrieve("revert payment service", top_k=3)
    fused = reciprocal_rank_fusion([bm25_hits, dense_hits], top_n=3)
    assert len(fused) >= 1
    assert fused[0].chunk.doc_id == "runbook-payments-rollback"

    golden_path = Path(__file__).resolve().parent.parent / "data" / "golden_qa.jsonl"
    report = evaluate_pipeline(
        pipeline, load_golden_cases(golden_path), search_mode="hybrid_rerank"
    )
    assert report.passed
    assert report.abstention_accuracy == 1.0
