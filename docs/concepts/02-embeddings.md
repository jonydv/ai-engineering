# 2. Embeddings

- **Pillar:** LLM Fundamentals
- **Implementation in this repo:** [`embeddings.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/embeddings.py)

## 1. How does it work?
Dense numeric vectors produced by an encoder model where semantically similar texts lie at a small angle (high cosine similarity) in high-dimensional space.

## 2. Why is it needed?
Exact keyword matching misses synonyms and paraphrases (e.g., 'revert' vs 'rollback'). Embeddings enable meaning-based retrieval, clustering, deduplication, and semantic caching.

## 3. When should you use it?
Use embeddings for semantic search, RAG retrieval, recommendation, anomaly detection, and semantic cache lookup.

## 4. What are its limitations and trade-offs?
Higher dimensions improve nuance but increase RAM/storage and search latency. Embeddings can struggle with exact IDs, error codes, and negation—pair them with lexical BM25 search.
