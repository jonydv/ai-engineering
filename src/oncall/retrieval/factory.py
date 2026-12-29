from oncall.core.settings import Settings
from oncall.retrieval.embeddings import FastEmbedEmbedder
from oncall.retrieval.reranker import FastEmbedReranker
from oncall.retrieval.search import Retriever
from oncall.retrieval.store import DEFAULT_SCHEMA, PgVectorStore


def build_retriever(settings: Settings, schema: str = DEFAULT_SCHEMA) -> Retriever:
    store = PgVectorStore.connect(settings.database_url, settings.embedding_dimension, schema)
    return Retriever(store, FastEmbedEmbedder(settings), FastEmbedReranker(settings))
