"""Retrieval plus the evidence-sufficiency gate.

The gate is deterministic and lives in code (not in the prompt) so that:
  * the `evidence_sufficient` boolean is reliable and reproducible, and
  * a weak/irrelevant question is refused BEFORE we ever call the LLM.
The prompt layer (see generation.py) reinforces this as a second line of defense.
"""

from dataclasses import dataclass
from typing import List, Tuple

from . import ingest
from .config import settings


@dataclass
class Evidence:
    document_id: str
    chunk_id: str
    similarity_score: float
    text: str
    title: str
    vector_id: str


def retrieve(question: str, top_k: int | None = None) -> List[Evidence]:
    top_k = top_k or settings.top_k
    query_vector = ingest.embed_query(question)
    matches = ingest.query(query_vector, top_k)

    evidence: List[Evidence] = []
    for match in matches:
        meta = match.get("metadata", {}) or {}
        evidence.append(
            Evidence(
                document_id=meta.get("document_id", "unknown"),
                chunk_id=meta.get("chunk_id", "unknown"),
                similarity_score=float(match.get("score", 0.0)),
                text=meta.get("text", ""),
                title=meta.get("title", ""),
                vector_id=match.get("id", ""),
            )
        )
    return evidence


def evaluate_evidence(evidence: List[Evidence]) -> Tuple[bool, List[Evidence]]:
    """Return (is_sufficient, qualifying_chunks).

    Sufficient when at least `min_evidence_chunks` chunks score at or above
    `similarity_threshold`.
    """
    qualifying = [
        e for e in evidence if e.similarity_score >= settings.similarity_threshold
    ]
    is_sufficient = len(qualifying) >= settings.min_evidence_chunks
    return is_sufficient, qualifying
