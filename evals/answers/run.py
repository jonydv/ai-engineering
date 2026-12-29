import argparse
import json
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TypeVar

from openai import APIError, RateLimitError
from pydantic import SecretStr

from oncall.core.constants import ENCODING, ModelAlias
from oncall.core.settings import Settings
from oncall.evaluation.answers import AnswerRecord, EmptyAnswerError, answer_case, summarize
from oncall.evaluation.cache import CacheMissError, CachingLLM
from oncall.evaluation.judge import judge_answer
from oncall.gateway.classifier import build_guard
from oncall.llm.client import OpenAICompatibleLLM, StructuredOutputError
from oncall.retrieval.corpus import load_corpus
from oncall.retrieval.evaluation import CaseCategory, GoldenCase, load_golden_cases
from oncall.retrieval.factory import build_retriever
from oncall.retrieval.pipeline import AnsweringPipeline

ROOT = Path(__file__).resolve().parent
GOLDEN_PATH = ROOT.parent / "retrieval" / "golden_qa.jsonl"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
RUBRIC_PATH = ROOT / "rubric.md"
MIN_INTERVAL_S = 3.5
RATE_LIMIT_WAITS_S = (15, 45, 90)
REFERENCE_CHARS = 4000
OFFLINE_KEY = "offline"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--judge-model", default=ModelAlias.LARGE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--category", choices=list(CaseCategory))
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-guard", action="store_true")
    parser.add_argument("--cached-only", action="store_true")
    return parser.parse_args()


def _spread(cases: list[GoldenCase], limit: int | None) -> list[GoldenCase]:
    if limit is None or limit >= len(cases):
        return cases
    step = len(cases) / limit
    return [cases[int(i * step)] for i in range(limit)]


ResultT = TypeVar("ResultT")


def _patiently(action: Callable[[], ResultT]) -> ResultT:
    for wait_s in RATE_LIMIT_WAITS_S:
        try:
            return action()
        except RateLimitError:
            time.sleep(wait_s)
    return action()


def main() -> None:
    args = _parse_args()
    settings = Settings()
    live = (
        None
        if args.cached_only
        else OpenAICompatibleLLM(settings, allow_fallback=False, max_retries=1)
    )
    llm = CachingLLM(live, CACHE_DIR, MIN_INTERVAL_S)
    resolver = live or OpenAICompatibleLLM(
        settings.model_copy(update={"llm_api_key": SecretStr(OFFLINE_KEY)})
    )
    models = [resolver.resolve_model(m) for m in args.model or [ModelAlias.SMALL]]
    judge_model = resolver.resolve_model(args.judge_model)
    rubric = RUBRIC_PATH.read_text(encoding=ENCODING)
    documents = {document.id: document.content for document in load_corpus()}
    retriever = build_retriever(settings)
    guard = None if args.no_guard else build_guard(settings)
    pipeline = AnsweringPipeline(retriever, llm, guard=guard)
    selected = [
        case for case in load_golden_cases(GOLDEN_PATH) if args.category in (None, case.category)
    ]
    cases = _spread(selected, args.limit)

    for model in models:
        records: list[AnswerRecord] = []
        stopped = ""
        for case in cases:
            try:
                record = _patiently(partial(answer_case, pipeline, case, model))
                if record.llm_called and not args.no_judge:
                    reference = "\n\n".join(
                        documents[doc_id][:REFERENCE_CHARS] for doc_id in case.expected_doc_ids
                    )
                    record.verdict = _patiently(
                        partial(
                            judge_answer,
                            llm,
                            judge_model,
                            rubric=rubric,
                            question=case.question,
                            context=record.context,
                            reference=reference,
                            answer=record.answer,
                        )
                    )
            except CacheMissError:
                continue
            except EmptyAnswerError:
                print(f"{case.id}: the model returned an empty answer", file=sys.stderr)
                continue
            except StructuredOutputError as error:
                print(f"{case.id}: judge returned invalid output: {error}", file=sys.stderr)
            except APIError as error:
                stopped = f"stopped at {case.id}: {type(error).__name__}"
                break
            records.append(record)

        RESULTS_DIR.mkdir(exist_ok=True)
        name = model.replace("/", "_").replace(":", "_")
        if args.category:
            name = f"{name}.{args.category}"
        (RESULTS_DIR / f"{name}.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in records), encoding=ENCODING
        )
        summary = summarize(records).model_dump()
        print(
            json.dumps(
                {"model": model, "judge": judge_model, "of": len(cases), **summary}, indent=2
            )
        )
        if stopped:
            print(f"{stopped}. Run the same command again to continue from the cache.")
            break
    retriever.store.close()


if __name__ == "__main__":
    main()
