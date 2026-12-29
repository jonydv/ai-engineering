# Knowledge RAG

Question answering over a small sample of runbooks, RFCs, security policies and postmortems, with inline citations and abstention when no retrieved passage matches the question.

| Module | Content |
| --- | --- |
| `chunking.py` | Fixed, recursive Markdown and embedding-similarity chunkers |
| `embeddings.py` | Offline hashing embedder, a stand-in for a real model |
| `vector_indexes.py` | Educational Flat, IVF, PQ and single-layer graph indexes |
| `retrieval.py` | BM25, dense search, reciprocal rank fusion, lexical reranker |
| `pipeline.py` | Retrieve, pack the context budget, generate, cite |
| `evaluation.py` | Recall, MRR and lexical overlap scores |

The sample corpus has 6 documents and 7 questions, so the scores only work as a regression check.

```bash
uv run python 01-enterprise-knowledge-rag/scripts/run_eval.py
uv run python 01-enterprise-knowledge-rag/scripts/benchmark_indexes.py
uv run uvicorn enterprise_rag.api:app
```
