from __future__ import annotations

from collections.abc import Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder

from oncall.core.settings import Settings


class FastEmbedReranker:
    def __init__(self, settings: Settings) -> None:
        self._model = TextCrossEncoder(
            model_name=settings.reranker_model, cache_dir=str(settings.model_cache_dir)
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(score) for score in self._model.rerank(query, list(texts))]
