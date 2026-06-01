"""FastAPI application exposing the single required endpoint: POST /ask.

This is intentionally a thin web layer. All decision logic lives in app.pipeline;
here we only validate input, call the pipeline, and translate operational failures
(missing keys, unreachable services) into clean HTTP errors instead of stack traces.
"""

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import logging_store
from .config import settings
from .pipeline import answer_question
from .schemas import AskRequest, AskResponse

logger = logging.getLogger("health_rag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging_store.init_db()
    yield


app = FastAPI(
    title="Document-Grounded Health AI Assistant",
    description=(
        "A small RAG backend for HFpEF / cardio-kidney-metabolic patient "
        "education, with an evidence-sufficiency gate, safety guardrails, and "
        "per-query research logging."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

import os

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def root() -> FileResponse:
    """Serve the chat UI."""
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.get("/health")
def health() -> dict:
    """Liveness probe + a quick view of whether required keys are configured."""
    return {
        "status": "ok",
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "openai_key_configured": bool(settings.openai_api_key),
        "pinecone_key_configured": bool(settings.pinecone_api_key),
    }


@app.get("/logs")
def get_logs() -> JSONResponse:
    """Export the research log as JSON. View at /logs in your browser."""
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            logging_store.export_json(f.name)
            with open(f.name) as fh:
                data = json.load(fh)
            os.unlink(f.name)
        return JSONResponse(data)
    except Exception as exc:
        logger.exception("Error exporting logs")
        raise HTTPException(status_code=500, detail=f"Error reading logs: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return answer_question(request.question)
    except RuntimeError as exc:
        # Raised when an API key is missing 
        logger.error("Configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc: 
        logger.exception("Unexpected error while answering question")
        raise HTTPException(
            status_code=502,
            detail=f"Upstream service error while processing the question: {exc}",
        ) from exc
