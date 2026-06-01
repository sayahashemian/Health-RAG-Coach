"""Grounded answer generation with faithful, validated citations.

The LLM is instructed to answer ONLY from the supplied chunks and to cite the
exact chunk IDs it used (e.g. [doc_1#chunk_0]). After generation we validate
those citations against the chunks actually retrieved and strip any the model
invented, so a citation in the final answer always points to real evidence.
"""

import re
from dataclasses import dataclass
from typing import List, Tuple

from openai import OpenAI

from .config import settings
from .retrieval import Evidence

PROMPT_TEMPLATE_NAME = "grounded_patient_answer_v2_xml"

_SYSTEM_PROMPT = """\
<role>
You are a careful, patient-friendly health education assistant for people
affected by HFpEF (heart failure with preserved ejection fraction) and
cardio-kidney-metabolic conditions. You are NOT a doctor.
</role>

<rules>
1. Answer ONLY using the information inside <context> chunks. Never use outside
   knowledge or assumptions.
2. CRITICAL: Just because chunks were retrieved does NOT mean you can answer.
   If the chunks do not contain the specific answer to the user's question, you
   MUST REFUSE. Do not try to infer, extrapolate, or guess. Refusal is safer
   than a partially-correct or made-up answer.
3. If you cannot answer the question from the provided context alone, say you do
   not have enough information rather than guessing.
4. Write in plain, supportive, easy-to-understand language for a patient.
5. Do not diagnose or give personal medical instructions. Encourage the reader
   to talk with their own healthcare provider.
6. Cite sources inline using the EXACT chunk tags from the context, in square
   brackets, right after the sentence they support, e.g. [doc_1#chunk_0].
7. End with a short "Sources:" line listing the chunk tags you used.
</rules>

<citation_format>
Use only chunk tags that appear in <context>. Do not invent tags. One sentence
may cite one or more tags: [doc_2#chunk_3].
</citation_format>

<example>
  <context>
    [doc_7#chunk_0] Staying hydrated helps the body regulate temperature.
    [doc_7#chunk_1] Adults are often advised to drink water throughout the day.
  </context>
  <question>Does drinking water help my body manage temperature?</question>

  <good_answer>
    Yes — staying hydrated helps your body regulate its temperature
    [doc_7#chunk_0]. A common suggestion is to drink water throughout the day
    [doc_7#chunk_1]. For advice tailored to you, please check with your
    healthcare provider.

    Sources: [doc_7#chunk_0] [doc_7#chunk_1]
  </good_answer>

  <bad_answer reason="uses outside knowledge not in context, invents a citation, and gives a specific personal instruction">
    You should drink exactly 8 glasses of water a day to flush toxins and boost
    metabolism [doc_9#chunk_5].
  </bad_answer>
</example>"""

_USER_TEMPLATE = (
    "<question>\n{question}\n</question>\n\n"
    "<context>\n{context}\n</context>\n\n"
    "Write the patient-friendly answer now, following every rule."
)

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_]+#chunk_\d+)\]")

_client: OpenAI | None = None


@dataclass
class GenerationResult:
    answer: str
    prompt_summary: str
    cited_ids: List[str]


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def _build_context(evidence: List[Evidence]) -> str:
    blocks = []
    for e in evidence:
        blocks.append(f"[{e.vector_id}] (source: {e.title})\n{e.text}")
    return "\n\n---\n\n".join(blocks)


def _validate_citations(answer: str, allowed_ids: set) -> Tuple[str, List[str]]:
    """Drop any citation tag not in the retrieved set; return cleaned answer and
    the list of valid cited IDs."""
    cited = []

    def _replace(match: re.Match) -> str:
        tag = match.group(1)
        if tag in allowed_ids:
            if tag not in cited:
                cited.append(tag)
            return match.group(0)
        return ""  # strip hallucinated citation

    cleaned = _CITATION_RE.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, cited


def generate_answer(question: str, evidence: List[Evidence]) -> GenerationResult:
    context = _build_context(evidence)
    user_prompt = _USER_TEMPLATE.format(question=question, context=context)

    resp = _get_client().chat.completions.create(
        model=settings.chat_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw_answer = resp.choices[0].message.content or ""

    allowed_ids = {e.vector_id for e in evidence}
    answer, cited_ids = _validate_citations(raw_answer, allowed_ids)

    prompt_summary = (
        f"template={PROMPT_TEMPLATE_NAME}; model={settings.chat_model}; "
        f"rules=answer-only-from-context, patient-friendly, no-diagnosis, "
        f"inline-citations[doc#chunk], refuse-if-insufficient; "
        f"chunks_provided={len(evidence)}"
    )
    return GenerationResult(
        answer=answer, prompt_summary=prompt_summary, cited_ids=cited_ids
    )
