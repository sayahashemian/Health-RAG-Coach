"""Chunking — ID convention and size discipline."""

import os

from app import chunking
from app.config import settings


def test_chunk_directory_produces_expected_ids():
    chunks = chunking.chunk_directory(
        settings.data_dir, settings.chunk_size, settings.chunk_overlap
    )
    assert chunks, "expected the data/ directory to yield chunks"

    for c in chunks:
        # vector_id follows Pinecone's "{document_id}#{chunk_id}" convention.
        assert c.vector_id == f"{c.document_id}#{c.chunk_id}"
        assert c.document_id.startswith("doc_")
        assert c.chunk_id.startswith("chunk_")
        assert c.text.strip()


def test_document_id_parsed_from_filename():
    assert chunking._document_id_from_filename("doc_3_hfpef_treatments.md") == "doc_3"
    assert chunking._document_id_from_filename("doc_1_overview.txt") == "doc_1"


def test_chunk_ids_are_sequential_per_document():
    chunks = chunking.chunk_directory(
        settings.data_dir, settings.chunk_size, settings.chunk_overlap
    )
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.document_id, []).append(c.chunk_id)
    for doc_id, chunk_ids in by_doc.items():
        expected = [f"chunk_{i}" for i in range(len(chunk_ids))]
        assert chunk_ids == expected, f"{doc_id} chunk IDs not sequential"


def test_long_paragraph_is_split_under_size():
    big = ". ".join([f"Sentence number {i} about the heart" for i in range(200)])
    pieces = chunking._split_long_paragraph(big, chunk_size=300)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
