"""Vector layer + ingestion, in one place.

This single module owns everything that talks to OpenAI embeddings and the
Pinecone index:

  * embedding helpers      -> embed_texts / embed_query
  * Pinecone index helpers -> ensure_index / get_index / upsert_chunks / query
  * the ingestion CLI      -> python -m app.ingest

Chunking lives in its own file (app/chunking.py) on purpose, since that's the one
piece of logic worth inspecting independently.

Run before serving the API:

    python -m app.ingest                 # chunk + embed + upsert
    python -m app.ingest --recreate      # delete the namespace first, then ingest
    python -m app.ingest --dry-run       # print the chunk plan, no API calls
"""

import argparse
import time
from typing import Dict, List

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

from . import chunking
from .config import settings

# OpenAI embeddings
_openai: OpenAI | None = None


def _get_openai() -> OpenAI:
    global _openai
    if _openai is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
        _openai = OpenAI(api_key=settings.openai_api_key)
    return _openai


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts; output order matches input order."""
    resp = _get_openai().embeddings.create(model=settings.embedding_model, input=texts)
    return [item.embedding for item in resp.data]


def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]


# Pinecone vector store (cosine metric)
_pc: Pinecone | None = None
_index = None


def _get_pc() -> Pinecone:
    global _pc
    if _pc is None:
        if not settings.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY is not set. Add it to your .env file.")
        _pc = Pinecone(api_key=settings.pinecone_api_key)
    return _pc


def get_index():
    global _index
    if _index is None:
        _index = _get_pc().Index(settings.pinecone_index_name)
    return _index


def ensure_index():
    """Create the index if it does not exist, then wait until it is ready."""
    pc = _get_pc()
    name = settings.pinecone_index_name
    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud, region=settings.pinecone_region
            ),
        )
    for _ in range(60):
        if pc.describe_index(name).to_dict().get("status", {}).get("ready"):
            break
        time.sleep(1)
    return get_index()


def upsert_chunks(chunks: List[chunking.Chunk], embeddings: List[List[float]]) -> int:
    vectors = [
        {
            "id": chunk.vector_id,
            "values": embedding,
            "metadata": {
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "source_file": chunk.source_file,
                "text": chunk.text,
            },
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]
    index = get_index()
    for start in range(0, len(vectors), 100):
        index.upsert(
            vectors=vectors[start : start + 100], namespace=settings.pinecone_namespace
        )
    return len(vectors)


def query(vector: List[float], top_k: int) -> List[Dict]:
    """Return a list of {id, score, metadata} dicts, highest score first."""
    res = get_index().query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        namespace=settings.pinecone_namespace,
    )
    # Handle both dict and QueryResponse object formats from Pinecone SDK
    if hasattr(res, "to_dict"):
        return res.to_dict().get("matches", [])
    elif hasattr(res, "matches"):
        return res.matches
    else:
        return []


# Ingestion CLI
def _embed_in_batches(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embed_texts(texts[start : start + batch_size]))
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest KB documents into Pinecone.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete all vectors in the namespace before ingesting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the chunk plan without embedding or upserting.",
    )
    args = parser.parse_args()

    chunks = chunking.chunk_directory(
        settings.data_dir, settings.chunk_size, settings.chunk_overlap
    )
    docs = sorted({c.document_id for c in chunks})
    print(f"Chunked {len(chunks)} chunks from {len(docs)} documents: {', '.join(docs)}")

    if args.dry_run:
        for c in chunks:
            preview = c.text[:70].replace("\n", " ")
            print(f"  {c.vector_id:<24} ({len(c.text):>4} chars)  {preview}…")
        print("\nDry run only — nothing was embedded or upserted.")
        return

    ensure_index()

    if args.recreate:
        try:
            get_index().delete(delete_all=True, namespace=settings.pinecone_namespace)
            print(f"Cleared namespace '{settings.pinecone_namespace}'.")
        except Exception as exc:  
            print(f"(Nothing to clear: {exc})")

    print(f"Embedding {len(chunks)} chunks with '{settings.embedding_model}'…")
    vectors = _embed_in_batches([c.text for c in chunks])

    count = upsert_chunks(chunks, vectors)
    print(
        f"Upserted {count} vectors into index '{settings.pinecone_index_name}' "
        f"(namespace '{settings.pinecone_namespace}'). Ingestion complete."
    )


if __name__ == "__main__":
    main()
