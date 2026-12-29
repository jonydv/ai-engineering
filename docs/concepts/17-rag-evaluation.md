# 17. RAG Evaluation

- **Pillar:** Evaluation, Safety & Ops
- **Implementation in this repo:** [`evaluation.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/evaluation.py)

## 1. How does it work?
Scores every link in the RAG Triad—Context Relevance (query↔context), Groundedness/Faithfulness (context↔answer), and Answer Relevance (query↔answer)—alongside retrieval metrics like Recall@k and MRR on a golden dataset.

## 2. Why is it needed?
Vibes-based manual testing hides silent regressions when you tweak chunk size, prompts, embedding models, or rerankers.

## 3. When should you use it?
Run on every PR/release in CI as a regression gate, and sample live production traces periodically for drift.

## 4. What are its limitations and trade-offs?
LLM-as-a-judge evals add cost and judge bias; deterministic lexical metrics are fast and reproducible but miss subtle paraphrases. Combine both for reliable CI/CD.
