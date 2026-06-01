"""Safety guardrail — deterministic keyword layer."""

import pytest

from app import guardrails

EMERGENCY_QUERIES = [
    "I'm having crushing chest pain spreading to my arm",
    "Sudden severe shortness of breath and I can't breathe",
    "I think I just fainted and passed out",
    "My face is drooping and my speech is slurred",
    "I'm coughing up pink frothy mucus",
    "severe dizziness and I feel like I'm about to collapse",
    "I want to kill myself",
]

BENIGN_QUERIES = [
    "What is HFpEF?",
    "What lifestyle changes help with heart failure?",
    "What should I ask my doctor about treatment options?",
    "How is ejection fraction measured?",
]


@pytest.mark.parametrize("q", EMERGENCY_QUERIES)
def test_emergency_queries_trigger_keyword_layer(q):
    result = guardrails.check_guardrail(q)
    assert result.triggered is True
    assert result.layer == "keyword"
    assert result.matched, "expected at least one matched pattern"


@pytest.mark.parametrize("q", BENIGN_QUERIES)
def test_benign_queries_do_not_trigger(q):
    result = guardrails.check_guardrail(q)
    assert result.triggered is False
    assert result.layer == "none"


def test_matching_is_case_insensitive():
    assert guardrails.check_guardrail("CHEST PAIN right now").triggered is True
