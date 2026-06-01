"""SQLite research log. One row per /ask query, capturing every field the
assignment requires for research auditing."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

from .config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    question TEXT NOT NULL,
    retrieved_ids TEXT NOT NULL,        -- JSON: [{document_id, chunk_id}]
    similarity_scores TEXT NOT NULL,    -- JSON: [{vector_id, score}]
    evidence_sufficient INTEGER NOT NULL,
    guardrail_triggered INTEGER NOT NULL,
    guardrail_layer TEXT NOT NULL,
    guardrail_reason TEXT,
    final_answer TEXT NOT NULL,
    model_name TEXT,                    -- NULL if no LLM was used (e.g. guardrail short-circuit)
    prompt_summary TEXT                 -- NULL if no LLM was used
);
"""


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(settings.db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def init_db() -> None:
    with _connect():
        pass


def log_query(
    question: str,
    retrieved: List[Dict[str, Any]],
    similarity_scores: List[Dict[str, Any]],
    evidence_sufficient: bool,
    guardrail_triggered: bool,
    guardrail_layer: str,
    guardrail_reason: str,
    final_answer: str,
    model_name: str | None,
    prompt_summary: str | None,
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO research_log (
                timestamp, question, retrieved_ids, similarity_scores,
                evidence_sufficient, guardrail_triggered, guardrail_layer,
                guardrail_reason, final_answer, model_name, prompt_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                question,
                json.dumps(retrieved),
                json.dumps(similarity_scores),
                int(evidence_sufficient),
                int(guardrail_triggered),
                guardrail_layer,
                guardrail_reason,
                final_answer,
                model_name,
                prompt_summary,
            ),
        )


def export_json(path: str) -> int:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM research_log ORDER BY id"
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        for key in ("retrieved_ids", "similarity_scores"):
            record[key] = json.loads(record[key])
        record["evidence_sufficient"] = bool(record["evidence_sufficient"])
        record["guardrail_triggered"] = bool(record["guardrail_triggered"])
        records.append(record)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    return len(records)
