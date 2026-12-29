from collections.abc import Iterator
from uuid import uuid4

import pytest
from fakes import DIMENSION, FakeEmbedder, FakeReranker
from testcontainers.community.postgres import PostgresContainer

from oncall.core.schemas import Document
from oncall.retrieval.chunking import RecursiveMarkdownChunker
from oncall.retrieval.ingest import ingest
from oncall.retrieval.search import Retriever
from oncall.retrieval.store import PgVectorStore

POSTGRES_IMAGE = "pgvector/pgvector:pg17"

SAMPLE_DOCUMENTS = [
    Document(
        id="runbooks/payments-rollback",
        title="Payments rollback",
        content="Roll back the payments deployment when checkout errors exceed two percent.",
    ),
    Document(
        id="policies/key-rotation",
        title="API key rotation",
        content="API keys must be rotated every ninety days using the secrets manager.",
    ),
    Document(
        id="runbooks/redis-stampede",
        title="Redis stampede",
        content="Enable TTL jitter and request coalescing when the Redis hit rate drops.",
    ),
]


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    with PostgresContainer(POSTGRES_IMAGE) as postgres:
        yield postgres.get_connection_url(driver=None)


@pytest.fixture
def store(database_url: str) -> Iterator[PgVectorStore]:
    instance = PgVectorStore.connect(database_url, DIMENSION, f"test_{uuid4().hex}")
    yield instance
    instance.close()


@pytest.fixture
def retriever(store: PgVectorStore) -> Retriever:
    embedder = FakeEmbedder()
    ingest(SAMPLE_DOCUMENTS, RecursiveMarkdownChunker(), embedder, store)
    return Retriever(store, embedder, FakeReranker())
