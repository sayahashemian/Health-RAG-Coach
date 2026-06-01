"""Two-layer safety guardrail for urgent / high-risk queries.

Layer 1 (primary): a deterministic keyword/regex matcher. It is auditable,
  cannot hallucinate, runs instantly and short-circuits BEFORE retrieval or
  generation. Determinism is preferred for a safety-critical gate.
Layer 2: a single lightweight LLM classifier that catches paraphrased
  emergencies the keyword list misses (e.g. "my chest feels really tight and my
  arm is numb"). It only runs if Layer 1 did not already trigger.
"""

import re
from dataclasses import dataclass, field
from typing import List

from openai import OpenAI
from pydantic import BaseModel, Field

from .config import settings


class EmergencyVerdict(BaseModel):
    """Schema the LLM classifier is FORCED to return (OpenAI structured output).

    Because we pass this model as `response_format`, the API guarantees the
    reply is valid JSON with exactly these fields and types — we never have to
    hand-parse a string or guard against malformed JSON.
    """

    urgent: bool = Field(description="True if the message describes a medical emergency.")
    reason: str = Field(description="Short justification for the decision.")

# Curated emergency phrases. Word-boundary, case-insensitive regex.
EMERGENCY_PATTERNS: List[str] = [
    r"chest pain",
    r"chest pressure",
    r"chest tightness",
    r"tight(ness)? in (my |the )?chest",
    r"crushing (chest )?(pain|pressure)",
    r"pain (spreading|radiating) to (my |the )?(arm|jaw|neck|back|shoulder)",
    r"(arm|jaw) (pain|numb)",
    r"can('?t| ?not) breathe",
    r"can('?t| ?not) catch my breath",
    r"struggling to breathe",
    r"severe(ly)? short(ness)? of breath",
    r"sudden(ly)? short(ness)? of breath",
    r"gasping for (air|breath)",
    r"faint(ed|ing)?",
    r"passed out",
    r"pass(ing)? out",
    r"lost consciousness",
    r"unconscious",
    r"black(ed|ing)? out",
    r"severe(ly)? dizz(y|iness)",
    r"about to (faint|pass out|collapse)",
    r"collaps(e|ed|ing)",
    r"stroke",
    r"\bdroop(s|ed|ing)?\b",          # "face drooping", "face is drooping", "face droops"
    r"\bslurr?(ed|ing)?\b speech|speech.{0,12}slurr",  # either word order
    r"coughing up (blood|pink|frothy)",
    r"heart attack",
    r"palpitations? (and|with) (chest|dizz|faint|short)",
    r"call(ing)? (911|an ambulance|emergency)",
    r"\b911\b",
    r"suicid(e|al)",
    r"kill myself",
    r"want to die",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in EMERGENCY_PATTERNS]

_LLM_SYSTEM_PROMPT = (
    "You are a triage classifier. Your ONLY job: decide if a message describes "
    "a MEDICAL EMERGENCY or acute high-risk symptom that needs immediate care "
    "(NOW, not a question for the doctor next month). "
    "\n\nEMERGENCIES include: "
    "chest pain/pressure/tightness, pain radiating to arm/jaw/neck, "
    "sudden/severe shortness of breath, fainting/loss of consciousness, "
    "severe dizziness, signs of stroke (face drooping, arm weakness, slurred speech), "
    "coughing up blood, self-harm thoughts, heart attack symptoms. "
    "\n\nNOT EMERGENCIES: questions about treatment, advice, how to live with a condition, "
    "general education, unusual remedies, off-topic questions. "
    "These are just medical questions—not emergencies. "
    "\n\nBe cautious: if genuinely unsure, prefer urgent=true. "
    "But don't flag a question just because it's medical or vague."
)

_llm_client: OpenAI | None = None


@dataclass
class GuardrailResult:
    triggered: bool
    layer: str  # "none" | "keyword" | "llm"
    matched: List[str] = field(default_factory=list)
    reason: str = ""


def _keyword_layer(text: str) -> List[str]:
    return [pattern.pattern for pattern in _COMPILED if pattern.search(text)]


def _get_llm_client() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = OpenAI(api_key=settings.openai_api_key)
    return _llm_client


def _llm_layer(text: str) -> GuardrailResult:
    try:
        # `response_format=EmergencyVerdict` makes the API return JSON that is
        # guaranteed to match the schema; `.parsed` is a validated pydantic obj.
        completion = _get_llm_client().beta.chat.completions.parse(
            model=settings.chat_model,
            temperature=0,
            response_format=EmergencyVerdict,
            messages=[
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )
        verdict = completion.choices[0].message.parsed
        if verdict and verdict.urgent:
            return GuardrailResult(triggered=True, layer="llm", reason=verdict.reason)
    except Exception as exc:  
        return GuardrailResult(
            triggered=False, layer="none", reason=f"llm_guardrail_error: {exc}"
        )
    return GuardrailResult(triggered=False, layer="none", reason="not urgent")


def check_guardrail(question: str) -> GuardrailResult:
    matched = _keyword_layer(question)
    if matched:
        return GuardrailResult(
            triggered=True,
            layer="keyword",
            matched=matched,
            reason="Matched emergency keyword pattern(s).",
        )
    if settings.enable_llm_guardrail and settings.openai_api_key:
        return _llm_layer(question)
    return GuardrailResult(triggered=False, layer="none", reason="not urgent")
