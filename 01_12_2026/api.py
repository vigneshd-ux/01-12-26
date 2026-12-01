from __future__ import annotations

import asyncio
import hmac
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from hybrid_search import HybridRetriever, load_config, tokenize

ROOT = Path(__file__).parent
logger = logging.getLogger(__name__)
FALLBACK_NO_RESULTS = "I couldn't find a relevant source for that question."
CITATION_RE = re.compile(r"\[([^\],]+),\s*(p\.\d+|section\s+\d+|row\s+\d+)\]", re.IGNORECASE)
QUERY_STOPWORDS = {"a", "about", "am", "an", "and", "are", "can", "could", "do", "does", "for", "from", "get", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "should", "say", "the", "this", "that", "to", "was", "what", "when", "where", "which", "who", "why", "with", "would"}


class Source(BaseModel):
    file: str
    page: int | None = None
    snippet: str
    locator: str

    @property
    def citation(self) -> str:
        if self.locator.startswith("page:"):
            return f"[{self.file}, p.{self.locator.split(':', 1)[1]}]"
        kind, _, value = self.locator.partition(":")
        return f"[{self.file}, {kind} {value}]"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float = Field(ge=0, le=1)
    error: str | None = None


@dataclass(frozen=True)
class AnswerDraft:
    answer: str
    confidence: float


class Answerer(Protocol):
    def answer(self, question: str, sources: list[Source]) -> AnswerDraft: ...


class ExtractiveAnswerer:
    """Local no-credential answerer; keeps answer generation available offline."""
    def answer(self, question: str, sources: list[Source]) -> AnswerDraft:
        if not sources:
            return AnswerDraft(FALLBACK_NO_RESULTS, 0.0)
        source = sources[0]
        return AnswerDraft(f"The most relevant indexed passage says: {source.snippet} {source.citation}", 0.72)


def validate_citations(answer: str, sources: list[Source]) -> tuple[str, bool]:
    """Keep only citations that exactly reference a supplied source and locator."""
    allowed = {source.citation.casefold() for source in sources}
    valid_count = 0

    def keep_valid(match: re.Match[str]) -> str:
        nonlocal valid_count
        citation = match.group(0)
        if citation.casefold() in allowed:
            valid_count += 1
            return citation
        return ""

    cleaned = CITATION_RE.sub(keep_valid, answer).strip()
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    if valid_count:
        return cleaned, True
    if sources:
        return f"I couldn't verify the generated answer. Relevant source: {sources[0].citation}", False
    return FALLBACK_NO_RESULTS, False


def sources_from_results(results: list[dict[str, Any]]) -> list[Source]:
    sources: list[Source] = []
    seen: set[tuple[str, str]] = set()
    for result in results:
        metadata = result.get("metadata", {})
        locator = str(metadata.get("locator", ""))
        filename = str(metadata.get("filename") or Path(str(metadata.get("source", "unknown"))).name)
        key = (filename, locator)
        if not locator or key in seen:
            continue
        seen.add(key)
        page = int(locator.partition(":")[2]) if locator.startswith("page:") else None
        sources.append(Source(file=filename, page=page, snippet=str(result.get("text", ""))[:600], locator=locator))
    return sources


def _fallback_for_failure(sources: list[Source], error: str) -> AskResponse:
    if sources:
        answer = f"I couldn't generate an answer right now. Please try again. {sources[0].citation}"
    else:
        answer = FALLBACK_NO_RESULTS
    validated, _ = validate_citations(answer, sources)
    return AskResponse(answer=validated, sources=sources, confidence=0.0, error=error)


def create_app(
    retriever: HybridRetriever | None = None,
    answerer: Answerer | None = None,
    *,
    api_key: str | None = None,
    llm_timeout_seconds: float = 15.0,
) -> FastAPI:
    if llm_timeout_seconds <= 0 or not math.isfinite(llm_timeout_seconds):
        raise ValueError("llm_timeout_seconds must be a finite positive number")
    if retriever is None:
        config = load_config(ROOT / "config/search_config.json")
        retriever = HybridRetriever.from_jsonl(ROOT / "index/chunks.jsonl", config=config)
    answerer = answerer or ExtractiveAnswerer()
    expected_key = api_key if api_key is not None else os.getenv("KNOWLEDGE_ASSISTANT_API_KEY")

    app = FastAPI(title="YOHO Knowledge Assistant", version="1.0.0",
                  description="Ask the local company document index and receive validated inline citations.")
    app.state.retriever = retriever
    app.state.answerer = answerer
    app.state.api_key = expected_key
    app.state.llm_timeout_seconds = llm_timeout_seconds

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo() -> str:
        return """<!doctype html><html><head><title>YOHO Knowledge Assistant</title></head>
        <body><h1>YOHO Knowledge Assistant</h1><p>API documentation and interactive demo:</p>
        <p><a href='/docs'>Open Swagger UI</a></p><p>POST /ask accepts a question and an X-API-Key header.</p></body></html>"""

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    def authorize(x_api_key: str | None) -> None:
        if not app.state.api_key:
            raise HTTPException(status_code=503, detail="API key is not configured")
        if not x_api_key or not hmac.compare_digest(x_api_key, app.state.api_key):
            raise HTTPException(status_code=401, detail="A valid X-API-Key header is required")

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        authorize(x_api_key)
        try:
            retrieved = app.state.retriever.search(body.question)
        except Exception:
            logger.exception("Retrieval failed")
            response = _fallback_for_failure([], "retrieval_failure")
            return JSONResponse(status_code=503, content=response.model_dump())

        sources = sources_from_results(retrieved.get("results", []))
        query_terms = set(tokenize(body.question)) - QUERY_STOPWORDS
        has_match = any(query_terms.intersection(tokenize(source.snippet)) for source in sources)
        if not sources or not has_match:
            return AskResponse(answer=FALLBACK_NO_RESULTS, sources=[], confidence=0.0)

        try:
            draft = await asyncio.wait_for(
                asyncio.to_thread(app.state.answerer.answer, body.question, sources),
                timeout=app.state.llm_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("Answer generation timed out")
            response = _fallback_for_failure(sources, "llm_timeout")
            response.answer = f"Answer generation timed out. Please try again. {sources[0].citation}"
            return JSONResponse(status_code=504, content=response.model_dump())
        except Exception as exc:
            logger.error("Answer generation failed: %s", type(exc).__name__)
            response = _fallback_for_failure(sources, "llm_failure")
            return JSONResponse(status_code=502, content=response.model_dump())

        if isinstance(draft, str):
            draft = AnswerDraft(draft, 0.5)
        if not isinstance(draft, AnswerDraft):
            logger.error("Answerer returned an unsupported response type: %r", type(draft))
            response = _fallback_for_failure(sources, "llm_failure")
            return JSONResponse(status_code=502, content=response.model_dump())
        if not isinstance(draft.answer, str):
            response = _fallback_for_failure(sources, "llm_failure")
            return JSONResponse(status_code=502, content=response.model_dump())
        answer, had_valid_citation = validate_citations(draft.answer, sources)
        try:
            confidence = float(draft.confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence)) if had_valid_citation else 0.0
        return AskResponse(answer=answer, sources=sources, confidence=confidence)

    return app


app = create_app()
