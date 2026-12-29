import argparse
import json
from pathlib import Path

from oncall.core.constants import ENCODING
from oncall.evaluation.answers import AnswerRecord, cohen_kappa

ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "human_labels.jsonl"
SAMPLE_SIZE = 30
LABEL_KEYS = ("faithful", "correct")


def _records(path: Path) -> list[AnswerRecord]:
    return [
        AnswerRecord.model_validate_json(line)
        for line in path.read_text(encoding=ENCODING).splitlines()
    ]


def export(results: Path) -> None:
    if LABELS_PATH.exists():
        raise SystemExit(f"{LABELS_PATH} already exists and may hold your labels")
    judged = [record for record in _records(results) if record.verdict is not None]
    rows = [
        {
            "case_id": record.case_id,
            "model": record.model,
            "question": record.question,
            "context": record.context,
            "answer": record.answer,
            "human_faithful": None,
            "human_correct": None,
        }
        for record in judged[:SAMPLE_SIZE]
    ]
    LABELS_PATH.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding=ENCODING)
    print(f"Wrote {len(rows)} of {SAMPLE_SIZE} answers to {LABELS_PATH}")


def score(results: Path) -> None:
    verdicts = {record.case_id: record.verdict for record in _records(results)}
    rows = [json.loads(line) for line in LABELS_PATH.read_text(encoding=ENCODING).splitlines()]
    for key in LABEL_KEYS:
        pairs = [
            (row[f"human_{key}"], getattr(verdicts[row["case_id"]], key))
            for row in rows
            if row[f"human_{key}"] is not None and verdicts.get(row["case_id"]) is not None
        ]
        if not pairs:
            print(f"{key}: no labels yet")
            continue
        human, judge = [h for h, _ in pairs], [j for _, j in pairs]
        agreement = sum(h == j for h, j in pairs) / len(pairs)
        print(
            f"{key}: n={len(pairs)} agreement={agreement:.2f} kappa={cohen_kappa(human, judge):.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "score"])
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    {"export": export, "score": score}[args.command](args.results)


if __name__ == "__main__":
    main()
