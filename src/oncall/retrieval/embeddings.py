from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from fastembed import TextEmbedding

from oncall.core.settings import Settings


class FastEmbedEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.name = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self._model = TextEmbedding(
            model_name=settings.embedding_model, cache_dir=str(settings.model_cache_dir)
        )

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return list(self._model.passage_embed(list(texts)))

    def embed_query(self, text: str) -> np.ndarray:
        vector: np.ndarray = next(iter(self._model.query_embed(text)))
        return vector
