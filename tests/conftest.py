"""Shared test fixtures.

These tests are hermetic: they exercise the deterministic logic (guardrails,
chunking, evidence gate, citation validation) WITHOUT any network calls or API
keys. We force the LLM guardrail layer off so the keyword layer is what's tested.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402


@pytest.fixture(autouse=True)
def _hermetic_settings():
    original_llm = settings.enable_llm_guardrail
    original_thresh = settings.similarity_threshold
    original_min = settings.min_evidence_chunks
    settings.enable_llm_guardrail = False  # keyword layer only, no OpenAI calls
    settings.similarity_threshold = 0.45
    settings.min_evidence_chunks = 1
    yield
    settings.enable_llm_guardrail = original_llm
    settings.similarity_threshold = original_thresh
    settings.min_evidence_chunks = original_min
