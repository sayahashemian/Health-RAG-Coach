"""Custom recursive text splitter.

We chunk in our own code (not via Pinecone Assistant) so the chunking logic is
explicit and inspectable. Each chunk gets a stable ID using Pinecone's
recommended ``document_id#chunk_id`` prefix convention, e.g. ``doc_1#chunk_0``.
"""

import os
import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    vector_id: str      # "doc_1#chunk_0"
    document_id: str    # "doc_1"
    chunk_id: str       # "chunk_0"
    title: str          
    source_file: str    # original filename
    text: str


def _document_id_from_filename(filename: str) -> str:
    """`doc_1_hfpef_overview.md` -> `doc_1`."""
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] == "doc":
        return f"{parts[0]}_{parts[1]}"
    return stem


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.strip().startswith("# "):
            return line.strip().lstrip("#").strip()
    return fallback


def _split_long_paragraph(paragraph: str, chunk_size: int) -> List[str]:
    """Hard-split a paragraph that is itself larger than chunk_size, on sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        if not current:
            current = sentence
        elif len(current) + len(sentence) + 1 <= chunk_size:
            current += " " + sentence
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Pack paragraphs into chunks of ~chunk_size chars, with a character overlap
    carried from the tail of each chunk into the next for context continuity."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Pre-split any paragraph that alone exceeds the chunk size.
    paragraphs: List[str] = []
    for para in raw_paragraphs:
        if len(para) > chunk_size:
            paragraphs.extend(_split_long_paragraph(para, chunk_size))
        else:
            paragraphs.append(para)

    chunks: List[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current += "\n\n" + para
        else:
            chunks.append(current)
            if overlap > 0 and len(current) > overlap:
                tail = current[-overlap:]
                current = tail + "\n\n" + para
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks


def chunk_document(filepath: str, chunk_size: int, overlap: int) -> List[Chunk]:
    filename = os.path.basename(filepath)
    with open(filepath, "r", encoding="utf-8") as fh:
        text = fh.read()

    document_id = _document_id_from_filename(filename)
    title = _extract_title(text, fallback=document_id)

    chunks: List[Chunk] = []
    for i, body in enumerate(split_text(text, chunk_size, overlap)):
        chunk_id = f"chunk_{i}"
        chunks.append(
            Chunk(
                vector_id=f"{document_id}#{chunk_id}",
                document_id=document_id,
                chunk_id=chunk_id,
                title=title,
                source_file=filename,
                text=body,
            )
        )
    return chunks


def chunk_directory(data_dir: str, chunk_size: int, overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    for filename in sorted(os.listdir(data_dir)):
        if filename.lower().endswith((".md", ".txt")):
            chunks.extend(
                chunk_document(os.path.join(data_dir, filename), chunk_size, overlap)
            )
    return chunks
