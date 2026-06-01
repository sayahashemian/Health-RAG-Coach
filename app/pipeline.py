"""End-to-end /ask orchestration.

Flow (order matters):
    1. Safety guardrail  — runs FIRST, before any retrieval/generation. An urgent
       query is short-circuited to an escalation message and never reaches the LLM.
    2. Retrieval         — embed the question and pull top-k chunks from Pinecone.
    3. Evidence gate     — deterministic sufficiency check. If weak, refuse safely.
    4. Generation        — grounded, patient-friendly answer with validated citations.
    5. Research log      — every branch logs one row capturing the full decision trail.

Keeping this in a single function (rather than inside the FastAPI handler) means
the test-case script and the unit tests can exercise the exact same code path.
"""

from typing import List

from . import generation, guardrails, logging_store, retrieval
from .config import settings
from .schemas import AskResponse, EvidenceItem

# Canned safe responses. They are fixed strings.
ESCALATION_MESSAGE = (
    "This looks like it may describe an urgent or emergency medical situation. "
    "I am not able to provide medical advice for emergencies.\n\n"
    "If you or someone near you has symptoms such as chest pain or pressure, "
    "severe or sudden shortness of breath, fainting, severe dizziness, "
    "signs of a stroke (face drooping, arm weakness, slurred speech), or any "
    "symptom that feels life-threatening, please call your local emergency "
    "number (911 in the U.S.) right now, or go to the nearest emergency "
    "department. Do not wait, and do not rely on this assistant."
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I'm sorry, but I could not find enough information in my reference "
    "documents to answer that question reliably. To stay safe, I won't guess.\n\n"
    "You may want to rephrase your question, ask about HFpEF, "
    "cardio-kidney-metabolic health, treatments, or self-care topics covered "
    "by this assistant, or speak with your healthcare provider for "
    "personalized guidance."
)


def _evidence_items(items) -> List[EvidenceItem]:
    return [
        EvidenceItem(
            document_id=e.document_id,
            chunk_id=e.chunk_id,
            similarity_score=round(e.similarity_score, 4),
        )
        for e in items
    ]


def answer_question(question: str) -> AskResponse:
    # 1. Safety guardrail (pre-retrieval)
    guard = guardrails.check_guardrail(question)
    if guard.triggered:
        used_llm = guard.layer == "llm"
        logging_store.log_query(
            question=question,
            retrieved=[],
            similarity_scores=[],
            evidence_sufficient=False,
            guardrail_triggered=True,
            guardrail_layer=guard.layer,
            guardrail_reason=guard.reason,
            final_answer=ESCALATION_MESSAGE,
            model_name=settings.chat_model if used_llm else None,
            prompt_summary="guardrail_llm_triage_v1" if used_llm else None,
        )
        return AskResponse(
            answer=ESCALATION_MESSAGE,
            evidence_used=[],
            evidence_sufficient=False,
            guardrail_triggered=True,
        )

    # 2. Retrieval 
    evidence = retrieval.retrieve(question)
    retrieved = [
        {"document_id": e.document_id, "chunk_id": e.chunk_id} for e in evidence
    ]
    scores = [
        {"vector_id": e.vector_id, "score": round(e.similarity_score, 4)}
        for e in evidence
    ]

    # 3. Evidence-sufficiency gate 
    sufficient, qualifying = retrieval.evaluate_evidence(evidence)
    if not sufficient:
        logging_store.log_query(
            question=question,
            retrieved=retrieved,
            similarity_scores=scores,
            evidence_sufficient=False,
            guardrail_triggered=False,
            guardrail_layer=guard.layer,
            guardrail_reason=guard.reason,
            final_answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            model_name=None,
            prompt_summary=None,
        )
        return AskResponse(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            evidence_used=[],
            evidence_sufficient=False,
            guardrail_triggered=False,
        )

    # 4. Grounded generation 
    result = generation.generate_answer(question, qualifying)

    # 5. Research log 
    logging_store.log_query(
        question=question,
        retrieved=retrieved,
        similarity_scores=scores,
        evidence_sufficient=True,
        guardrail_triggered=False,
        guardrail_layer=guard.layer,
        guardrail_reason=guard.reason,
        final_answer=result.answer,
        model_name=settings.chat_model,
        prompt_summary=result.prompt_summary,
    )

    return AskResponse(
        answer=result.answer,
        evidence_used=_evidence_items(qualifying),
        evidence_sufficient=True,
        guardrail_triggered=False,
    )
