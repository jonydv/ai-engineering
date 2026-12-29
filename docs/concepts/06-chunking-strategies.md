# 6. Chunking Strategies

- **Pillar:** Retrieval & Knowledge
- **Implementation in this repo:** [`chunking.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/chunking.py)

## 1. How does it work?
Splits long documents into searchable passages using fixed token windows, recursive structural separators (headers/paragraphs/sentences), or semantic topic-shift boundaries—usually with overlap to preserve cross-boundary context.

## 2. Why is it needed?
Whole documents exceed embedding limits and dilute vector similarity; tiny fragments lose surrounding meaning.

## 3. When should you use it?
Start with recursive Markdown/structure-aware chunking with ~10-20% overlap. Use semantic chunking for unstructured transcripts or long narrative prose.

## 4. What are its limitations and trade-offs?
Smaller chunks improve precision but risk losing context; larger chunks improve context but lower retrieval precision and consume more LLM prompt tokens.
