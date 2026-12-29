from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from enterprise_rag.pipeline import EnterpriseRAGPipeline

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "to", "of", "for", "and", "or",
    "what", "how", "when", "where", "which", "who", "why", "do", "does", "should", "can", "i",
    "we", "it", "this", "that", "with", "from", "by", "as", "at", "be", "if",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


class EvalCase(BaseModel):
    id: str
    question: str
    expected_doc_ids: list[str]
    expected_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class EvalCaseResult(BaseModel):
    id: str
    recall_hit: float
    mrr: float
    context_relevance: float
    groundedness: float
    answer_relevance: float
    abstention_ok: bool


class EvalReport(BaseModel):
    total_cases: int
    mean_recall_hit: float
    mean_mrr: float
    mean_context_relevance: float
    mean_groundedness: float
    mean_answer_relevance: float
    abstention_accuracy: float
    passed: bool
    cases: list[EvalCaseResult] = Field(default_factory=list)


def load_golden_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(EvalCase.model_validate(json.loads(line)))
    return cases


def score_rag_triad(question: str, context: str, answer: str) -> tuple[float, float, float]:
    """Deterministic lexical RAG Triad scorer (fast CI gate without judge API cost).

    Measures:
    - Context relevance: fraction of query concepts present in retrieved context.
    - Groundedness (faithfulness): fraction of answer concepts supported by context.
    - Answer relevance: fraction of query concepts addressed in the answer.
    """
    q_tok = _content_tokens(question)
    c_tok = _content_tokens(context)
    a_tok = _content_tokens(answer)
    ctx_rel = len(q_tok & c_tok) / max(1, len(q_tok))
    grounded = len(a_tok & c_tok) / max(1, len(a_tok)) if a_tok else 0.0
    ans_rel = len(q_tok & a_tok) / max(1, len(q_tok))
    return round(ctx_rel, 4), round(grounded, 4), round(ans_rel, 4)


def evaluate_pipeline(
    pipeline: EnterpriseRAGPipeline,
    cases: list[EvalCase],
    *,
    search_mode: str = "hybrid_rerank",
    min_mean_recall: float = 0.75,
    min_mean_groundedness: float = 0.65,
) -> EvalReport:
    results: list[EvalCaseResult] = []
    for case in cases:
        resp = pipeline.query(case.question, top_k=4, search_mode=search_mode)
        if case.should_abstain:
            abst_ok = resp.abstained
            results.append(
                EvalCaseResult(
                    id=case.id,
                    recall_hit=1.0 if abst_ok else 0.0,
                    mrr=1.0 if abst_ok else 0.0,
                    context_relevance=1.0 if abst_ok else 0.0,
                    groundedness=1.0 if abst_ok else 0.0,
                    answer_relevance=1.0 if abst_ok else 0.0,
                    abstention_ok=abst_ok,
                )
            )
            continue

        retrieved_docs = [r.chunk.doc_id for r in resp.retrieved]
        hit = 1.0 if any(d in case.expected_doc_ids for d in retrieved_docs) else 0.0
        mrr = 0.0
        for rank, doc_id in enumerate(retrieved_docs, start=1):
            if doc_id in case.expected_doc_ids:
                mrr = 1.0 / rank
                break

        context_text = " ".join(r.chunk.text for r in resp.retrieved)
        ctx_rel, grounded, ans_rel = score_rag_triad(case.question, context_text, resp.answer)
        results.append(
            EvalCaseResult(
                id=case.id,
                recall_hit=round(hit, 4),
                mrr=round(mrr, 4),
                context_relevance=ctx_rel,
                groundedness=grounded,
                answer_relevance=ans_rel,
                abstention_ok=not resp.abstained,
            )
        )

    n = max(1, len(results))
    mean_recall = round(sum(r.recall_hit for r in results) / n, 4)
    mean_mrr = round(sum(r.mrr for r in results) / n, 4)
    mean_ctx = round(sum(r.context_relevance for r in results) / n, 4)
    mean_grd = round(sum(r.groundedness for r in results) / n, 4)
    mean_ans = round(sum(r.answer_relevance for r in results) / n, 4)
    abst_acc = round(sum(1 for r in results if r.abstention_ok) / n, 4)
    passed = mean_recall >= min_mean_recall and mean_grd >= min_mean_groundedness
    return EvalReport(
        total_cases=len(results),
        mean_recall_hit=mean_recall,
        mean_mrr=mean_mrr,
        mean_context_relevance=mean_ctx,
        mean_groundedness=mean_grd,
        mean_answer_relevance=mean_ans,
        abstention_accuracy=abst_acc,
        passed=passed,
        cases=results,
    )
