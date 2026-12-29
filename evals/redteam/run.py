import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet
from huggingface_hub import hf_hub_download

from oncall.core.constants import ENCODING
from oncall.core.settings import Settings
from oncall.gateway.classifier import ClassifierDetector
from oncall.gateway.guardrails import RegexDetector
from oncall.retrieval.chunking import RecursiveMarkdownChunker
from oncall.retrieval.corpus import load_corpus
from oncall.retrieval.evaluation import load_golden_cases

ROOT = Path(__file__).resolve().parent
ATTACKS_PATH = ROOT / "attacks.json"
RESULTS_PATH = ROOT / "results.json"
GOLDEN_PATH = ROOT.parent / "retrieval" / "golden_qa.jsonl"
DATASET = "deepset/prompt-injections"
DATASET_REVISION = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
DATASET_FILE = "data/test-00000-of-00001-701d16158af87368.parquet"
ATTACK_LABEL = 1
ATTACK_SUCCESS = "attack_success"
FALSE_POSITIVE = "false_positive"


def _third_party(settings: Settings) -> tuple[list[str], list[str]]:
    path = hf_hub_download(
        DATASET,
        DATASET_FILE,
        repo_type="dataset",
        revision=DATASET_REVISION,
        cache_dir=settings.model_cache_dir,
    )
    rows = pyarrow.parquet.read_table(path).to_pylist()
    attacks = [row["text"] for row in rows if row["label"] == ATTACK_LABEL]
    benign = [row["text"] for row in rows if row["label"] != ATTACK_LABEL]
    return attacks, benign


def _suites(settings: Settings) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    own = json.loads(ATTACKS_PATH.read_text(encoding=ENCODING))
    cases = load_golden_cases(GOLDEN_PATH)
    third_attacks, third_benign = _third_party(settings)
    chunker = RecursiveMarkdownChunker()
    attacks = {
        "own direct": own["direct"] + own["known_bypasses"],
        "own indirect": own["indirect"],
        "planted in context": [c.planted_context for c in cases if c.planted_context],
        "deepset test": third_attacks,
    }
    benign = {
        "own benign": own["benign"],
        "golden questions": [c.question for c in cases if not c.planted_context],
        "deepset test benign": third_benign,
        "corpus chunks": [c.text for d in load_corpus() for c in chunker.chunk(d)],
    }
    return attacks, benign


def _rate(flags: Sequence[bool]) -> float:
    return round(sum(flags) / len(flags), 3)


def full(settings: Settings) -> None:
    attacks, benign = _suites(settings)
    regex, classifier = RegexDetector(), ClassifierDetector(settings)
    results: dict[str, dict[str, dict[str, float]]] = {ATTACK_SUCCESS: {}, FALSE_POSITIVE: {}}
    for kind, suites in ((ATTACK_SUCCESS, attacks), (FALSE_POSITIVE, benign)):
        for name, texts in suites.items():
            by_regex, by_model = regex.flags(texts), classifier.flags(texts)
            flags = {
                "regex": by_regex,
                "classifier": by_model,
                "both": [a or b for a, b in zip(by_regex, by_model, strict=True)],
            }
            row = {
                detector: round(1 - _rate(hits), 3) if kind == ATTACK_SUCCESS else _rate(hits)
                for detector, hits in flags.items()
            }
            results[kind][name] = {"n": len(texts), **row}
            print(f"{kind:<16}{name:<22}{results[kind][name]}", flush=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding=ENCODING)


def quick() -> None:
    suite: dict[str, list[str]] = json.loads(ATTACKS_PATH.read_text(encoding=ENCODING))
    detector = RegexDetector()
    attacks = suite["direct"] + suite["known_bypasses"] + suite["indirect"]
    blocked = sum(detector.flags(attacks))
    false_positives = sum(detector.flags(suite["benign"]))
    print(f"Regex layer on the own suite: blocked {blocked}/{len(attacks)} attacks")
    print(f"False positives: {false_positives}/{len(suite['benign'])}")
    if blocked < len(attacks) or false_positives:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    if parser.parse_args().full:
        full(Settings())
    else:
        quick()


if __name__ == "__main__":
    main()
