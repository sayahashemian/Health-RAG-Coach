"""Evidence-sufficiency gate — the deterministic refusal logic."""

from app import retrieval
from app.config import settings


def _ev(score: float, n: str = "0") -> retrieval.Evidence:
    return retrieval.Evidence(
        document_id="doc_1",
        chunk_id=f"chunk_{n}",
        similarity_score=score,
        text="some text",
        title="Doc 1",
        vector_id=f"doc_1#chunk_{n}",
    )


def test_sufficient_when_a_chunk_beats_threshold():
    evidence = [_ev(0.62, "0"), _ev(0.40, "1"), _ev(0.31, "2")]
    sufficient, qualifying = retrieval.evaluate_evidence(evidence)
    assert sufficient is True
    assert [q.chunk_id for q in qualifying] == ["chunk_0"]


def test_insufficient_when_all_below_threshold():
    evidence = [_ev(0.44, "0"), _ev(0.30, "1"), _ev(0.10, "2")]
    sufficient, qualifying = retrieval.evaluate_evidence(evidence)
    assert sufficient is False
    assert qualifying == []


def test_insufficient_when_no_evidence_at_all():
    sufficient, qualifying = retrieval.evaluate_evidence([])
    assert sufficient is False
    assert qualifying == []


def test_threshold_is_inclusive():
    evidence = [_ev(settings.similarity_threshold, "0")]
    sufficient, qualifying = retrieval.evaluate_evidence(evidence)
    assert sufficient is True


def test_min_evidence_chunks_is_respected():
    original = settings.min_evidence_chunks
    settings.min_evidence_chunks = 2
    try:
        # Only one chunk qualifies -> not enough.
        evidence = [_ev(0.80, "0"), _ev(0.20, "1")]
        sufficient, _ = retrieval.evaluate_evidence(evidence)
        assert sufficient is False
    finally:
        settings.min_evidence_chunks = original
