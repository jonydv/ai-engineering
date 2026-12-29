# 5. Retrieval-Augmented Generation (RAG)

- **Pillar:** Retrieval & Knowledge
- **Implementation in this repo:** [`pipeline.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/pipeline.py)

## 1. How does it work?
Retrieves relevant external passages from a knowledge index at query time, injects them into the LLM context window, and instructs the model to answer with inline citations and abstain when evidence is missing.

## 2. Why is it needed?
LLMs have frozen training cutoffs and no access to private enterprise data; RAG grounds answers in live, auditable sources.

## 3. When should you use it?
Use RAG whenever facts change frequently, you need source citations, or strict access control (ACLs) must apply per user/document.

## 4. What are its limitations and trade-offs?
Adds retrieval latency and token cost, and fails if the retriever misses the right chunk (garbage in, garbage out). Requires evaluation of both retrieval and generation stages.
