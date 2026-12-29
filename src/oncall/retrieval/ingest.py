from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pydantic import BaseModel

from oncall.core.schemas import Document
from oncall.retrieval.chunking import ChunkingStrategy
from oncall.retrieval.models import Embedder
from oncall.retrieval.store import PgVectorStore


class IngestReport(BaseModel):
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks: int = 0


def _content_hash(document: Document, signature: str) -> str:
    payload = "\0".join((signature, document.title, document.source, document.content))
    return hashlib.sha256(payload.encode()).hexdigest()


def ingest(
    documents: Sequence[Document],
    chunker: ChunkingStrategy,
    embedder: Embedder,
    store: PgVectorStore,
) -> IngestReport:
    report = IngestReport()
    known = store.content_hashes()
    signature = f"{chunker.signature}:{embedder.name}"
    for document in documents:
        content_hash = _content_hash(document, signature)
        if known.get(document.id) == content_hash:
            report.unchanged += 1
            continue
        chunks = chunker.chunk(document)
        search_texts = [f"{document.title}\n{chunk.text}" for chunk in chunks]
        store.replace_document(
            document, content_hash, chunks, search_texts, embedder.embed_documents(search_texts)
        )
        if document.id in known:
            report.updated += 1
        else:
            report.added += 1
    stale = sorted(set(known) - {document.id for document in documents})
    if stale:
        store.delete_documents(stale)
    report.removed = len(stale)
    report.chunks = store.chunk_count()
    return report
