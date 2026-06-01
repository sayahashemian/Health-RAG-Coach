"""Citation validation — hallucinated citations must be stripped."""

from app import generation


def test_valid_citations_are_kept():
    allowed = {"doc_1#chunk_0", "doc_2#chunk_1"}
    answer = "Eat less salt [doc_1#chunk_0]. Stay active [doc_2#chunk_1]."
    cleaned, cited = generation._validate_citations(answer, allowed)
    assert "[doc_1#chunk_0]" in cleaned
    assert "[doc_2#chunk_1]" in cleaned
    assert set(cited) == allowed


def test_hallucinated_citation_is_stripped():
    allowed = {"doc_1#chunk_0"}
    answer = "Real fact [doc_1#chunk_0]. Made-up fact [doc_9#chunk_99]."
    cleaned, cited = generation._validate_citations(answer, allowed)
    assert "[doc_1#chunk_0]" in cleaned
    assert "doc_9#chunk_99" not in cleaned
    assert cited == ["doc_1#chunk_0"]


def test_duplicate_citations_listed_once():
    allowed = {"doc_1#chunk_0"}
    answer = "A [doc_1#chunk_0]. B [doc_1#chunk_0]."
    _, cited = generation._validate_citations(answer, allowed)
    assert cited == ["doc_1#chunk_0"]
