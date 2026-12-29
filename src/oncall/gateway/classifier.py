from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from oncall.core.settings import Settings
from oncall.gateway.guardrails import InjectionGuard, RegexDetector

MODEL_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "onnx/tokenizer.json"
CPU_PROVIDER = "CPUExecutionProvider"
MAX_TOKENS = 512
WINDOW_STRIDE = 64
INJECTION_LABEL = 1


class ClassifierDetector:
    def __init__(self, settings: Settings) -> None:
        self.threshold = settings.injection_threshold
        files = {
            name: hf_hub_download(
                settings.injection_classifier_model,
                name,
                revision=settings.injection_classifier_revision,
                cache_dir=settings.model_cache_dir,
            )
            for name in (MODEL_FILE, TOKENIZER_FILE)
        }
        self._tokenizer = Tokenizer.from_file(files[TOKENIZER_FILE])
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS, stride=WINDOW_STRIDE)
        self._tokenizer.no_padding()
        self._session = onnxruntime.InferenceSession(files[MODEL_FILE], providers=[CPU_PROVIDER])
        self._inputs = {item.name for item in self._session.get_inputs()}

    def _probability(self, encoding: Any) -> float:
        feeds = {
            "input_ids": np.array([encoding.ids], dtype=np.int64),
            "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
        }
        logits = self._session.run(None, {k: v for k, v in feeds.items() if k in self._inputs})[0]
        row = np.asarray(logits)[0]
        exponent = np.exp(row - row.max())
        return float(exponent[INJECTION_LABEL] / exponent.sum())

    def score(self, text: str) -> float:
        encoding = self._tokenizer.encode(text)
        return max(self._probability(window) for window in [encoding, *encoding.overflowing])

    def flags(self, texts: Sequence[str]) -> list[bool]:
        return [self.score(text) >= self.threshold for text in texts]


def build_guard(settings: Settings) -> InjectionGuard:
    if settings.injection_classifier_enabled:
        return InjectionGuard(RegexDetector(), ClassifierDetector(settings))
    return InjectionGuard(RegexDetector())
