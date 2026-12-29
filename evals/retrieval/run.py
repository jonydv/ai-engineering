import argparse
import json
from pathlib import Path

from oncall.core.constants import ENCODING
from oncall.core.settings import Settings
from oncall.retrieval.chunking import get_chunker
from oncall.retrieval.constants import ChunkingStrategyName, SearchMode
from oncall.retrieval.corpus import load_corpus
from oncall.retrieval.evaluation import evaluate_retrieval, load_golden_cases
from oncall.retrieval.factory import build_retriever
from oncall.retrieval.ingest import ingest
from oncall.retrieval.store import DEFAULT_SCHEMA

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_qa.jsonl"
SCHEMA_PREFIX = "eval_"
BASELINE_PATH = GOLDEN_PATH.with_name("baseline.json")
GATED_METRICS = ("recall", "mrr", "ndcg")
TOLERANCE = 0.03


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chunker",
        choices=list(ChunkingStrategyName),
        default=ChunkingStrategyName.RECURSIVE,
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    return parser.parse_args()


def regressions(results: dict[str, dict[str, float]]) -> list[str]:
    baseline = json.loads(BASELINE_PATH.read_text(encoding=ENCODING))
    return [
        f"{mode} {metric}: {results[mode][metric]:.3f} < {expected[metric]:.3f} - {TOLERANCE}"
        for mode, expected in baseline.items()
        for metric in GATED_METRICS
        if results[mode][metric] < expected[metric] - TOLERANCE
    ]


def main() -> None:
    args = _parse_args()
    chunker_name = ChunkingStrategyName(args.chunker)
    schema = (
        DEFAULT_SCHEMA
        if chunker_name == ChunkingStrategyName.RECURSIVE
        else f"{SCHEMA_PREFIX}{chunker_name}"
    )
    retriever = build_retriever(Settings(), schema)
    chunker = get_chunker(chunker_name)
    report = ingest(load_corpus(), chunker, retriever.embedder, retriever.store)
    cases = load_golden_cases(GOLDEN_PATH)

    print(f"\nchunker={chunker.signature} chunks={report.chunks} cases={len(cases)}")
    print(
        f"{'mode':<15}{'recall@5':>9}{'mrr':>8}{'ndcg@10':>9}"
        f"{'answered':>10}{'abstained':>11}{'ms':>8}"
    )
    results: dict[str, dict[str, float]] = {}
    for mode in SearchMode:
        result = evaluate_retrieval(retriever, cases, mode)
        results[mode] = {metric: round(getattr(result, metric), 3) for metric in GATED_METRICS}
        print(
            f"{mode:<15}{result.recall:>9.3f}{result.mrr:>8.3f}{result.ndcg:>9.3f}"
            f"{result.answered:>10.3f}{result.abstained:>11.3f}{result.mean_latency_ms:>8.0f}"
        )
    retriever.store.close()
    if args.write_baseline:
        BASELINE_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding=ENCODING)
    if args.check and (failures := regressions(results)):
        raise SystemExit("Retrieval quality regressed:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
