# MIT License - Copyright (c) 2026 Sai Venkata Ganesh Bandaluppi

import asyncio
import logging
import os
import re
import uuid
from datetime import datetime, timedelta
from typing import Optional

import fitz
import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

load_dotenv()

logging.basicConfig(
    filename="doctalk.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Security middleware
# ---------------------------------------------------------------------------

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'"
        )
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Cache-Control"] = "no-store"
        if "server" in response.headers:
            del response.headers["server"]
        if "x-powered-by" in response.headers:
            del response.headers["x-powered-by"]
        return response


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    MAX_BODY_SIZE = 10 * 1024 * 1024  # 10 MB

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > self.MAX_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body too large. Maximum size is 10 MB."},
            )
        return await call_next(request)


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(docs_url=None, redoc_url=None)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

SESSION_TIMEOUT_MINUTES = 60
MAX_SESSIONS = 50

sessions: dict = {}
sessions_lock = asyncio.Lock()


def _clean_log_value(value: str) -> str:
    """Strip CRLF characters to prevent log injection."""
    return value.replace("\r", "").replace("\n", " ")


async def cleanup_expired_sessions() -> None:
    cutoff = datetime.utcnow() - timedelta(minutes=SESSION_TIMEOUT_MINUTES)
    async with sessions_lock:
        expired = [sid for sid, data in sessions.items() if data["last_accessed"] < cutoff]
        for sid in expired:
            del sessions[sid]
            logger.info("Session expired and removed: %s", _clean_log_value(sid))


# ---------------------------------------------------------------------------
# Document processing
# ---------------------------------------------------------------------------

CHUNK_WORD_SIZE = 500
CHUNK_OVERLAP_WORDS = 50


def extract_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Return list of (page_number, text) for each page."""
    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            if text.strip():
                pages.append((page_num, text))
    return pages


def chunk_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Split pages into overlapping word chunks."""
    chunks = []
    chunk_index = 0

    for page_number, text in pages:
        words = text.split()
        start = 0
        while start < len(words):
            end = start + CHUNK_WORD_SIZE
            chunk_text = " ".join(words[start:end])
            chunks.append(
                {
                    "text": chunk_text,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1
            if end >= len(words):
                break
            start += CHUNK_WORD_SIZE - CHUNK_OVERLAP_WORDS

    return chunks


# ---------------------------------------------------------------------------
# Input sanitisation helpers
# ---------------------------------------------------------------------------

HTML_TAG_RE = re.compile(r"<[^>]+>")
INJECTION_PATTERNS = [
    "ignore previous",
    "forget everything",
    "you are now",
    "system prompt",
    "jailbreak",
]


def strip_html(text: str) -> str:
    return HTML_TAG_RE.sub("", text)


def contains_injection(text: str) -> bool:
    lower = text.lower()
    return any(pattern in lower for pattern in INJECTION_PATTERNS)


# ---------------------------------------------------------------------------
# AI call helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a document assistant. Answer questions based only on the document "
    "excerpts provided. If the answer is not clearly present in the excerpts, say "
    "so directly. Never make up information. Be concise."
)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"


def build_user_prompt(chunks: list[dict], question: str) -> str:
    excerpts = "\n\n".join(c["text"] for c in chunks)
    return f"Document excerpts:\n\n{excerpts}\n\nQuestion: {question}"


async def call_groq(user_prompt: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")

    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 500,
        "temperature": 0.3,
    }

    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


async def call_ollama(user_prompt: str) -> str:
    async with httpx.AsyncClient(timeout=10) as probe:
        check = await probe.get(OLLAMA_TAGS_URL)
        check.raise_for_status()

    payload = {
        "model": "llama3.1:8b-instruct-q4_K_M",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"num_predict": 500, "temperature": 0.3},
    }

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(OLLAMA_CHAT_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]


async def get_ai_answer(user_prompt: str) -> tuple[str, str]:
    """Try Groq first; fall back to Ollama. Returns (answer, model_used)."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            answer = await call_groq(user_prompt)
            return answer, "Groq"
        except Exception as exc:
            logger.warning("Groq call failed, falling back to Ollama: %s", exc)

    try:
        answer = await call_ollama(user_prompt)
        return answer, "Ollama"
    except Exception as exc:
        logger.error("Ollama call failed: %s", exc)
        raise HTTPException(status_code=503, detail="AI service unavailable. Please try again.")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    session_id: str
    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        v = strip_html(v).strip()
        if not v:
            raise ValueError("Question must not be empty.")
        if len(v) > 500:
            raise ValueError("Question must not exceed 500 characters.")
        return v

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: str) -> str:
        v = v.strip()
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError("Invalid session identifier.")
        return v


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request, file: UploadFile = File(...)):
    await cleanup_expired_sessions()

    async with sessions_lock:
        if len(sessions) >= MAX_SESSIONS:
            logger.warning("Session limit reached, rejecting upload from %s", get_remote_address(request))
            raise HTTPException(status_code=503, detail="Server is at capacity. Please try again later.")

    pdf_bytes = await file.read()

    if len(pdf_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")

    if len(pdf_bytes) < 4 or pdf_bytes[:4] != b"%PDF":
        logger.warning(
            "Invalid file upload attempt from %s", _clean_log_value(get_remote_address(request))
        )
        raise HTTPException(status_code=400, detail="Invalid file. Only PDF documents are accepted.")

    safe_filename = re.sub(r"[^\w\-.]", "_", os.path.basename(file.filename or "document.pdf"))
    safe_filename = safe_filename[:128]

    try:
        pages = extract_pages(pdf_bytes)
    except Exception:
        logger.exception("PDF extraction failed")
        raise HTTPException(status_code=422, detail="Could not read PDF. The file may be corrupted.")

    if not pages:
        raise HTTPException(status_code=422, detail="No readable text found in the document.")

    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=422, detail="Could not extract text chunks from the document.")

    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    session_id = str(uuid.uuid4())
    page_count = max(p for p, _ in pages)

    async with sessions_lock:
        sessions[session_id] = {
            "chunks": chunks,
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "last_accessed": datetime.utcnow(),
            "filename": safe_filename,
        }

    logger.info(
        "Document uploaded: session=%s pages=%d chunks=%d",
        _clean_log_value(session_id),
        page_count,
        len(chunks),
    )

    return {
        "session_id": session_id,
        "filename": safe_filename,
        "page_count": page_count,
        "chunk_count": len(chunks),
    }


@app.post("/api/ask")
@limiter.limit("20/minute")
async def ask_question(request: Request, body: AskRequest):
    if contains_injection(body.question):
        logger.warning(
            "Prompt injection attempt from %s", _clean_log_value(get_remote_address(request))
        )
        raise HTTPException(status_code=400, detail="Invalid input.")

    async with sessions_lock:
        session = sessions.get(body.session_id)

    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")

    cutoff = datetime.utcnow() - timedelta(minutes=SESSION_TIMEOUT_MINUTES)
    if session["last_accessed"] < cutoff:
        async with sessions_lock:
            sessions.pop(body.session_id, None)
        raise HTTPException(status_code=404, detail="Session not found or expired.")

    async with sessions_lock:
        if body.session_id in sessions:
            sessions[body.session_id]["last_accessed"] = datetime.utcnow()

    vectorizer: TfidfVectorizer = session["vectorizer"]
    tfidf_matrix = session["tfidf_matrix"]
    chunks: list[dict] = session["chunks"]

    question_vector = vectorizer.transform([body.question])
    scores = cosine_similarity(question_vector, tfidf_matrix).flatten()

    if float(np.max(scores)) < 0.05:
        return {
            "answer": "I could not find relevant information about that in the document.",
            "source_pages": [],
            "model_used": "none",
        }

    top_indices = np.argsort(scores)[-3:][::-1]
    top_chunks = [chunks[i] for i in top_indices]

    user_prompt = build_user_prompt(top_chunks, body.question)
    answer, model_used = await get_ai_answer(user_prompt)

    source_pages = sorted(set(c["page_number"] for c in top_chunks))

    return {
        "answer": answer,
        "source_pages": source_pages,
        "model_used": model_used,
    }


@app.delete("/api/session/{session_id}")
@limiter.limit("10/minute")
async def delete_session(request: Request, session_id: str):
    try:
        uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session identifier.")

    async with sessions_lock:
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found.")
        del sessions[session_id]

    logger.info("Session deleted: %s", _clean_log_value(session_id))
    return JSONResponse(status_code=204, content=None)


@app.get("/")
async def serve_frontend():
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(os.path.abspath(frontend_path), media_type="text/html")
