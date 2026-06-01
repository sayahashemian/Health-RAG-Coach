"""Pydantic request/response models for the /ask endpoint."""

from typing import List

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The patient's question.")


class EvidenceItem(BaseModel):
    document_id: str
    chunk_id: str
    similarity_score: float


class AskResponse(BaseModel):
    answer: str
    evidence_used: List[EvidenceItem]
    evidence_sufficient: bool
    guardrail_triggered: bool
