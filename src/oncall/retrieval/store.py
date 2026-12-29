from __future__ import annotations

from collections.abc import Sequence
from typing import Any, LiteralString

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from oncall.core.schemas import Chunk, Document, ScoredChunk
from oncall.retrieval.constants import RetrieverName

DEFAULT_SCHEMA = "public"

_SCHEMA_STATEMENTS: tuple[LiteralString, ...] = (
    "CREATE SCHEMA IF NOT EXISTS {schema}",
    """
    CREATE TABLE IF NOT EXISTS {documents} (
        id text PRIMARY KEY,
        title text NOT NULL,
        source text NOT NULL,
        content_hash text NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS {chunks} (
        id text PRIMARY KEY,
        doc_id text NOT NULL REFERENCES {documents} (id) ON DELETE CASCADE,
        position integer NOT NULL,
        body text NOT NULL,
        search_text text NOT NULL,
        embedding vector({dimension}) NOT NULL,
        lexemes tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED
    )
    """,
    "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON {chunks} USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS chunks_lexemes_idx ON {chunks} USING gin (lexemes)",
)

_LEXICAL_QUERY: LiteralString = """
    WITH request AS (
        SELECT NULLIF(replace(plainto_tsquery('english', %(query)s)::text, '&', '|'), '')::tsquery AS terms
    )
    SELECT c.id, c.doc_id, c.position, c.body, d.title, d.source,
           ts_rank(c.lexemes, request.terms, 1) AS score
    FROM {chunks} c JOIN {documents} d ON d.id = c.doc_id CROSS JOIN request
    WHERE c.lexemes @@ request.terms
    ORDER BY score DESC, c.id
    LIMIT %(limit)s
"""

_DENSE_QUERY: LiteralString = """
    SELECT c.id, c.doc_id, c.position, c.body, d.title, d.source,
           1 - (c.embedding <=> %(embedding)s) AS score
    FROM {chunks} c JOIN {documents} d ON d.id = c.doc_id
    ORDER BY c.embedding <=> %(embedding)s
    LIMIT %(limit)s
"""


def _to_scored_chunk(row: tuple[Any, ...], retriever: RetrieverName) -> ScoredChunk:
    chunk_id, doc_id, position, body, title, source, score = row
    chunk = Chunk(
        id=chunk_id,
        doc_id=doc_id,
        text=body,
        index=position,
        metadata={"title": title, "source": source},
    )
    return ScoredChunk(chunk=chunk, score=float(score), retriever=retriever)


class PgVectorStore:
    def __init__(
        self,
        connection: psycopg.Connection[tuple[Any, ...]],
        dimension: int,
        schema: str = DEFAULT_SCHEMA,
    ) -> None:
        self._connection = connection
        self._dimension = dimension
        self._names = {
            "schema": sql.Identifier(schema),
            "documents": sql.Identifier(schema, "documents"),
            "chunks": sql.Identifier(schema, "chunks"),
        }

    @classmethod
    def connect(cls, url: str, dimension: int, schema: str = DEFAULT_SCHEMA) -> PgVectorStore:
        connection = psycopg.connect(url, autocommit=True)
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(connection)
        store = cls(connection, dimension, schema)
        store.create_schema()
        return store

    def close(self) -> None:
        self._connection.close()

    def _query(self, statement: LiteralString) -> sql.Composed:
        return sql.SQL(statement).format(**self._names, dimension=sql.Literal(self._dimension))

    def create_schema(self) -> None:
        for statement in _SCHEMA_STATEMENTS:
            self._connection.execute(self._query(statement))

    def content_hashes(self) -> dict[str, str]:
        rows = self._connection.execute(self._query("SELECT id, content_hash FROM {documents}"))
        return dict(rows.fetchall())

    def chunk_count(self) -> int:
        row = self._connection.execute(self._query("SELECT count(*) FROM {chunks}")).fetchone()
        return int(row[0]) if row else 0

    def replace_document(
        self,
        document: Document,
        content_hash: str,
        chunks: Sequence[Chunk],
        search_texts: Sequence[str],
        embeddings: Sequence[np.ndarray],
    ) -> None:
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.execute(self._query("DELETE FROM {documents} WHERE id = %s"), (document.id,))
            cursor.execute(
                self._query(
                    "INSERT INTO {documents} (id, title, source, content_hash) VALUES (%s, %s, %s, %s)"
                ),
                (document.id, document.title, document.source, content_hash),
            )
            cursor.executemany(
                self._query(
                    "INSERT INTO {chunks} (id, doc_id, position, body, search_text, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s)"
                ),
                [
                    (chunk.id, document.id, chunk.index, chunk.text, search_text, embedding)
                    for chunk, search_text, embedding in zip(
                        chunks, search_texts, embeddings, strict=True
                    )
                ],
            )

    def delete_documents(self, document_ids: Sequence[str]) -> None:
        self._connection.execute(
            self._query("DELETE FROM {documents} WHERE id = ANY(%s)"), (list(document_ids),)
        )

    def search_lexical(self, query: str, limit: int) -> list[ScoredChunk]:
        rows = self._connection.execute(
            self._query(_LEXICAL_QUERY), {"query": query, "limit": limit}
        )
        return [_to_scored_chunk(row, RetrieverName.LEXICAL) for row in rows.fetchall()]

    def search_dense(self, embedding: np.ndarray, limit: int) -> list[ScoredChunk]:
        rows = self._connection.execute(
            self._query(_DENSE_QUERY), {"embedding": embedding, "limit": limit}
        )
        return [_to_scored_chunk(row, RetrieverName.DENSE) for row in rows.fetchall()]
