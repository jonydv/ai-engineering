import hashlib
import re
from collections.abc import Sequence

import numpy as np

from oncall.llm.client import DeterministicMockLLM, LLMRequest

DIMENSION = 64


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class FakeEmbedder:
    name = "fake-embedder"
    dimension = DIMENSION

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in _words(text):
            vector[hashlib.blake2b(word.encode(), digest_size=2).digest()[0] % DIMENSION] += 1.0
        vector[0] += 1e-6
        normalized: np.ndarray = vector / np.linalg.norm(vector)
        return normalized

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self.embed_query(text) for text in texts]


class FakeReranker:
    stopwords = frozenset(
        ["the", "a", "an", "is", "are", "how", "do", "i", "to", "of", "who", "what", "on", "my"]
    )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        terms = set(_words(query)) - self.stopwords
        return [float(4 * len(terms & set(_words(text))) - 6) for text in texts]


def scripted_llm(*replies: str) -> DeterministicMockLLM:
    pending = list(replies)
    return DeterministicMockLLM(handler=lambda request: pending.pop(0))


def citing_llm() -> DeterministicMockLLM:
    def answer(request: LLMRequest) -> str:
        found = re.search(r"\[[^\[\]\s]+#c\d+\]", request.messages[-1].content)
        citation = found.group(0) if found else ""
        return f"Follow the runbook {citation} and also [made/up#c9]."

    return DeterministicMockLLM(handler=answer)
