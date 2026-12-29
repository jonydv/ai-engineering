from oncall.core.settings import Settings
from oncall.retrieval.chunking import get_chunker
from oncall.retrieval.constants import ChunkingStrategyName
from oncall.retrieval.corpus import load_corpus
from oncall.retrieval.embeddings import FastEmbedEmbedder
from oncall.retrieval.ingest import ingest
from oncall.retrieval.store import PgVectorStore


def main() -> None:
    settings = Settings()
    embedder = FastEmbedEmbedder(settings)
    store = PgVectorStore.connect(settings.database_url, settings.embedding_dimension)
    chunker = get_chunker(ChunkingStrategyName.RECURSIVE)
    print(ingest(load_corpus(), chunker, embedder, store).model_dump_json(indent=2))
    store.close()


if __name__ == "__main__":
    main()
