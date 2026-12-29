from __future__ import annotations

import json
import sys
from pathlib import Path

from enterprise_rag.constants import ChunkingStrategyName, SearchMode
from enterprise_rag.corpus import load_sample_enterprise_corpus
from enterprise_rag.evaluation import evaluate_pipeline, load_golden_cases
from enterprise_rag.pipeline import EnterpriseRAGPipeline

JSON_FLAG = "--json"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    cases = load_golden_cases(root / "data" / "golden_qa.jsonl")
    docs = load_sample_enterprise_corpus()
    pipeline = EnterpriseRAGPipeline(docs, chunking_strategy=ChunkingStrategyName.RECURSIVE)

    print("\nRAG Retrieval & Triad Evaluation")
    print("-" * 88)
    print(
        f"{'Mode':<15} {'Recall@4':>9} {'MRR':>8} {'CtxRel':>8} "
        f"{'Grounded':>9} {'AnsRel':>8} {'Abstain':>8} {'Pass':>6}"
    )
    print("-" * 88)

    final_report = None
    for mode in SearchMode:
        report = evaluate_pipeline(pipeline, cases, search_mode=mode)
        print(
            f"{mode:<15} {report.mean_recall_hit:>9.3f} {report.mean_mrr:>8.3f} "
            f"{report.mean_context_relevance:>8.3f} {report.mean_groundedness:>9.3f} "
            f"{report.mean_answer_relevance:>8.3f} {report.abstention_accuracy:>8.3f} "
            f"{'YES' if report.passed else 'NO':>6}"
        )
        if mode == SearchMode.HYBRID_RERANK:
            final_report = report

    assert final_report is not None
    if JSON_FLAG in sys.argv:
        print(json.dumps(final_report.model_dump(), indent=2))
    if not final_report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
