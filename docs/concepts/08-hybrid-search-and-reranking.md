# 8. Hybrid Search & Reranking

- **Pillar:** Retrieval & Knowledge
- **Implementation in this repo:** [`retrieval.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/retrieval.py)

## 1. How does it work?
Combines sparse lexical retrieval (BM25) with dense vector search, merges rankings via Reciprocal Rank Fusion (RRF), and re-scores top candidates jointly with a Cross-Encoder.

## 2. Why is it needed?
Dense vectors miss exact codes/IDs (e.g., `ERR_PAY_502`); BM25 misses paraphrases. RRF merges incomparable scores cleanly, and Cross-Encoders inspect query-passage token interactions directly.

## 3. When should you use it?
Default best practice for enterprise RAG—especially on technical docs, legal contracts, logs, and product catalogs.

## 4. What are its limitations and trade-offs?
Cross-encoder reranking is slower per pair than bi-encoders, so run it only on the top `k` (e.g., 20-50) candidates returned by hybrid search.
