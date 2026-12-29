# 01 — Enterprise Knowledge RAG

Internal engineering knowledge assistant indexing RFCs, SRE runbooks, security policies, and postmortems with strict inline citations and automatic abstention when evidence is missing.

## Concepts Covered

- **Tokens & Context Windows** (`ai_shared.tokens.ContextBudgetManager`)
- **Embeddings** (`src/enterprise_rag/embeddings.py`)
- **Chunking Strategies** — Fixed, Recursive Markdown, Semantic (`src/enterprise_rag/chunking.py`)
- **Vector Indexes** — Flat, HNSW, IVF, PQ (`src/enterprise_rag/vector_indexes.py`)
- **Hybrid Search & Reranking** — BM25 + Dense + RRF + Cross-Encoder Rerank (`src/enterprise_rag/retrieval.py`)
- **RAG Pipeline** — Grounded generation, `[doc#chunk]` citations, abstention (`src/enterprise_rag/pipeline.py`)
- **RAG Evaluation** — RAG Triad + Recall@k/MRR CI gate (`src/enterprise_rag/evaluation.py`)

## Run Locally

```bash
# Compare Flat, HNSW, IVF, and PQ
uv run python 01-enterprise-knowledge-rag/scripts/benchmark_indexes.py

# Compare BM25 vs Dense vs Hybrid vs Hybrid+Rerank on golden QA dataset
uv run python 01-enterprise-knowledge-rag/scripts/run_eval.py

# Start FastAPI server
uv run uvicorn enterprise_rag.api:app --app-dir 01-enterprise-knowledge-rag/src --reload
```
