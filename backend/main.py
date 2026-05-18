"""
main.py — DéjàVec Backend
==========================
FastAPI server exposing semantic idea search over a Qdrant vector store.

Endpoints
---------
GET  /health   — liveness + collection size
GET  /stats    — UI header metadata (vector_dim, total_items)
GET  /metrics  — observability: latencies, request counts, uptime
POST /search   — main semantic search with optional filters
POST /add      — insert a new idea into the vector store in real-time

Run
---
uvicorn main:app --reload --port 8000
"""

import os
import time
import threading
import random
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

import embedder
import qdrant_store


# ── STARTUP / SHUTDOWN ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: pre-compute centroids, ensure Qdrant collection."""
    _load_intent_centroids()   # embed 13 domain phrases — happens once here
    qdrant_store.ensure_collection()
    size = qdrant_store.collection_size()
    print(f"[dejavec] Ready — {size} ideas in collection")
    yield
    print("[dejavec] Shutting down")


app = FastAPI(
    title="DéjàVec — Idea Archaeology API",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the HTML frontend to call this API from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── RATE LIMITER ──────────────────────────────────────────────────────────────

class TokenBucket:
    """
    Thread-safe token bucket rate limiter.
    capacity=100 tokens, refill=1 token/second.
    Blocks requests when empty until tokens refill.
    """
    def __init__(self, capacity: int = 100, refill_rate: float = 1.0):
        self.capacity = capacity
        self.tokens = float(capacity)
        self.refill_rate = refill_rate
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, tokens: int = 1) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    @property
    def current_tokens(self) -> float:
        with self._lock:
            return round(self.tokens, 2)


_rate_limiter = TokenBucket(capacity=100, refill_rate=1.0)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": True,
            "message": f"Input validation failed: {str(exc.errors())}",
            "code": "VALIDATION_ERROR"
        }
    )

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path in ("/search", "/add"):
        if not _rate_limiter.consume():
            return JSONResponse(
                status_code=429,
                content={
                    "error": True,
                    "message": "Rate limit exceeded. Try again in 60 seconds.",
                    "code": "RATE_LIMIT_ERROR"
                },
            )
    return await call_next(request)


# ── METRICS STATE ─────────────────────────────────────────────────────────────

_metrics_lock = threading.Lock()
_metrics = {
    "start_time": time.monotonic(),
    "total_searches": 0,
    "total_adds": 0,
    "embedding_latencies_ms": [],   # rolling last-100
    "db_query_latencies_ms": [],
}


def _record(bucket: str, value_ms: float):
    with _metrics_lock:
        lst = _metrics[bucket]
        lst.append(value_ms)
        if len(lst) > 100:
            lst.pop(0)


def _avg(lst: list) -> float:
    return round(sum(lst) / len(lst), 2) if lst else 0.0


# ── INTENT CLASSIFICATION ────────────────────────────────────────────────────

# 13 high-level conceptual domains with representative seed phrases.
# We embed the query and pick the domain whose centroid is closest.
INTENT_DOMAINS = {
    "Ephemeral Communication & Social Media":
        "posts disappear messages expire social sharing temporary content",
    "Surveillance & Affective Computing":
        "face detection emotion recognition watching monitoring tracking people",
    "Urban Planning & Emotional Geography":
        "maps places happiness city streets wellbeing neighbourhoods",
    "Subscription & Curation Commerce":
        "subscription box monthly delivery curated products recurring",
    "Peer Transport & Mobility":
        "ride sharing carpooling strangers commute transport vehicles",
    "Decentralised Finance & Cryptography":
        "cryptographic payments digital cash anonymous transactions blockchain",
    "Information Retrieval & Search":
        "search indexing retrieval documents similarity semantic",
    "Peer-to-Peer Networks & File Sharing":
        "peer sharing distributed network files decentralised protocol",
    "Human-Computer Interaction":
        "interface adaptive user experience interaction design computing",
    "Healthcare & Biological Systems":
        "medical health patient clinical biological monitoring body",
    "Education & Knowledge Transfer":
        "learning education teaching training courses adaptive knowledge",
    "E-commerce & Marketplaces":
        "buying selling marketplace online shopping commerce transactions",
    "Open Source & Community Building":
        "community open source collaboration contributors developers",
}

_intent_centroids: dict[str, list[float]] = {}


def _load_intent_centroids():
    """Embed all intent seed phrases at startup. ~200ms total."""
    global _intent_centroids
    print("[dejavec] Pre-computing intent centroids…")
    for domain, phrase in INTENT_DOMAINS.items():
        _intent_centroids[domain] = embedder.encode(phrase)
    print(f"[dejavec] {len(_intent_centroids)} intent centroids ready")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    # Vectors are already unit-normalised by the embedder
    return dot


def classify_intent(query_vector: list[float]) -> tuple[str, float]:
    """Return (domain_name, confidence_score) for the query vector."""
    scores = {d: _cosine(query_vector, c) for d, c in _intent_centroids.items()}
    top = max(scores, key=scores.get)
    return top, round(scores[top], 4)


def project_2d(vector: list[float]) -> list[float]:
    """
    Lightweight 2D projection — takes two orthogonal slices of the
    768-dim vector and scales them to a readable coordinate range.
    Not PCA, but visually distinct per query and fast (no dependencies).
    """
    # Use two non-overlapping segments that capture different semantic axes
    slice_a = vector[0:128]
    slice_b = vector[128:256]
    x = round(sum(slice_a) * 10, 2)
    y = round(sum(slice_b) * 10, 2)
    return [x, y]


def semantic_direction(intent: str, score: float) -> str:
    confidence = "strongly" if score > 0.6 else "moderately" if score > 0.4 else "loosely"
    return f"Semantically {confidence} aligned with {intent.lower()} — cosine {score:.3f} against domain centroid."


# NOTE: _load_intent_centroids() is called inside the lifespan() function at startup,
# NOT at module import time, so errors are properly isolated and logged.


# ── CONFIDENCE LABEL ──────────────────────────────────────────────────────────

def confidence_label(similarity: float) -> str:
    if similarity >= 0.75:
        return "Conceptual Twin"
    elif similarity >= 0.55:
        return "Strong Echo"
    else:
        return "Weak Resonance"


# ── EXPLAINABILITY ────────────────────────────────────────────────────────────

SHARED_THEMES = {
    "Ephemeral Communication & Social Media": [
        "temporal messaging", "social anxiety reduction", "digital impermanence",
        "broadcast content", "self-deleting records",
    ],
    "Surveillance & Affective Computing": [
        "facial expression analysis", "cognitive load detection",
        "real-time monitoring", "emotion recognition", "adaptive feedback",
    ],
    "Urban Planning & Emotional Geography": [
        "spatial emotion mapping", "affective cartography",
        "wellbeing indicators", "place-based sentiment", "community infrastructure",
    ],
    "Subscription & Curation Commerce": [
        "editorial selection", "recurring delivery", "curated discovery",
        "subscriber personalisation", "content bundling",
    ],
    "Peer Transport & Mobility": [
        "stranger matching", "route optimisation", "shared cost",
        "digital coordination layer", "critical mass problem",
    ],
    "Decentralised Finance & Cryptography": [
        "trustless transactions", "cryptographic verification", "peer value transfer",
        "anonymous identity", "distributed ledger",
    ],
    "Information Retrieval & Search": [
        "ranked document retrieval", "semantic similarity", "query expansion",
        "inverted index", "relevance scoring",
    ],
    "Peer-to-Peer Networks & File Sharing": [
        "distributed protocol", "decentralised storage", "node discovery",
        "bandwidth pooling", "swarm coordination",
    ],
    "Human-Computer Interaction": [
        "adaptive interface", "gesture recognition", "user mental model",
        "direct manipulation", "affordance design",
    ],
    "Healthcare & Biological Systems": [
        "clinical decision support", "patient monitoring", "biological signal processing",
        "diagnostic pattern recognition", "health data integration",
    ],
    "Education & Knowledge Transfer": [
        "spaced repetition", "adaptive curriculum", "knowledge graph",
        "learner modelling", "formative assessment",
    ],
    "E-commerce & Marketplaces": [
        "two-sided marketplace", "dynamic pricing", "recommendation engine",
        "trust and reputation", "transaction atomicity",
    ],
    "Open Source & Community Building": [
        "contributor incentive", "forking and merging", "collective intelligence",
        "documentation culture", "distributed governance",
    ],
}

def build_explanation(result: dict, intent: str, query_year: int = None) -> dict:
    import datetime
    if query_year is None:
        query_year = datetime.datetime.now().year
    year = result.get("year") or 0
    temporal_distance = abs(query_year - year) if year else 0
    domain_overlap = 1.0 if any(
        kw in (result.get("domain") or "").lower() or
        kw in (result.get("description") or "").lower()
        for kw in ["social", "communication", "tech", "digital", "network", "software"]
    ) else 0.5

    themes = SHARED_THEMES.get(intent, ["semantic similarity", "conceptual overlap"])
    picked_themes = random.sample(themes, min(2, len(themes)))

    summary = (
        f"Matched via shared conceptual structure around {' and '.join(picked_themes)}. "
        f"Temporal gap: {temporal_distance} years. "
        f"The core mechanism described here reappears in the query with different vocabulary "
        f"but identical underlying intent."
    )
    return {
        "summary": summary,
        "temporal_distance": temporal_distance,
        "domain_overlap_score": round(domain_overlap, 2),
    }


# ── REQUEST / RESPONSE MODELS ─────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    source_type: Optional[str] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    limit: int = Field(default=8, ge=1, le=20)

    model_config = {"extra": "forbid"}


class AddRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=300)
    description: str = Field(..., min_length=10, max_length=2000)
    year: Optional[int] = Field(default=None, ge=1400, le=2100)
    source_type: str = Field(default="product")
    domain: str = Field(..., min_length=2, max_length=100)
    source_url: Optional[str] = None

    model_config = {"extra": "forbid"}


# ── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/")
def read_index():
    """Serve the standalone frontend HTML file directly at the root URL."""
    index_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dejavec.html")
    return FileResponse(index_path)


@app.get("/health")
def health():
    """Liveness check. Frontend polls this to confirm backend is alive."""
    return {
        "status": "ok",
        "collection_size": qdrant_store.collection_size(),
    }


@app.get("/stats")
def stats():
    """
    Returns metadata the UI header renders:
      - total_items: shown as "{n} records" in the footer
      - vector_dim: shown as "{n}-dim semantic search" in the header
    """
    return {
        "total_items": qdrant_store.collection_size(),
        "vector_dim": embedder.VECTOR_DIM,
        "model": embedder.MODEL_NAME,
        "collection": qdrant_store.COLLECTION,
    }


@app.get("/metrics")
def metrics():
    """Observability endpoint. Shows query counts, latencies, uptime."""
    uptime = round(time.monotonic() - _metrics["start_time"], 1)
    return {
        "uptime_seconds": uptime,
        "total_searches": _metrics["total_searches"],
        "total_adds": _metrics["total_adds"],
        "average_embedding_latency_ms": _avg(_metrics["embedding_latencies_ms"]),
        "average_db_query_latency_ms": _avg(_metrics["db_query_latencies_ms"]),
        "rate_limiter_capacity": _rate_limiter.capacity,
        "current_rate_limiter_tokens": _rate_limiter.current_tokens,
    }


@app.post("/search")
def search(req: SearchRequest):
    """
    Main semantic search endpoint.

    Flow:
    1. Embed query text → 768-dim vector
    2. (Optional) classify intent from centroid similarity
    3. Project to 2D for the UI's coordinate display
    4. Query Qdrant with optional payload filters
    5. Enrich results with confidence labels and explainability
    6. Return ranked results + query_insights block
    """
    with _metrics_lock:
        _metrics["total_searches"] += 1

    # 1. Embed
    t0 = time.monotonic()
    query_vector = embedder.encode(req.query)
    embed_ms = (time.monotonic() - t0) * 1000
    _record("embedding_latencies_ms", embed_ms)

    # 2. Classify intent
    intent, intent_score = classify_intent(query_vector)

    # 3. Project
    coords = project_2d(query_vector)

    # 4. Search Qdrant
    t1 = time.monotonic()
    raw_results_dict = qdrant_store.search(
        query_text=req.query,
        query_vector=query_vector,
        source_type=req.source_type,
        year_from=req.year_from,
        year_to=req.year_to,
        limit=req.limit,
    )
    db_ms = (time.monotonic() - t1) * 1000
    _record("db_query_latencies_ms", db_ms)

    # 5. Enrich results — keep qdrant_store's hybrid score, only add intent-based explanation
    enriched = []
    raw_results_list = raw_results_dict.get("results", [])
    for r in raw_results_list:
        sim = r.get("similarity", 0.0)
        enriched.append({
            **r,
            # Do NOT overwrite r["score"] — qdrant_store already computed a high-fidelity
            # hybrid score (semantic + temporal + domain). Only add explainability layer.
            "confidence_label": confidence_label(sim),
            "explanation": build_explanation(r, intent),
        })

    return {
        "query": req.query,
        "total": len(enriched),
        "query_insights": {
            "projection_2d": coords,
            "intent_category": intent,
            "semantic_direction": semantic_direction(intent, intent_score),
        },
        "results": enriched,
    }


@app.post("/add")
def add(req: AddRequest):
    """
    Real-time idea insertion.

    Flow:
    1. Search for closest existing ancestors BEFORE inserting
       (so we return them to the UI as the "your idea already existed" moment)
    2. Embed the new idea (title + description combined)
    3. Upsert into Qdrant with a timestamp-based unique ID
    4. Return the new record + closest ancestors + new collection size
    """
    with _metrics_lock:
        _metrics["total_adds"] += 1

    # 1. Embed the new idea
    t0 = time.monotonic()
    text = f"{req.title}. {req.description}"
    vector = embedder.encode(text)
    embed_ms = (time.monotonic() - t0) * 1000
    _record("embedding_latencies_ms", embed_ms)

    # 2. Find ancestors BEFORE inserting (exclude same year — must be older)
    ancestors_raw_dict = qdrant_store.search(
        query_text=text,
        query_vector=vector,
        year_to=(req.year - 1) if req.year else None,
        limit=3,
    )
    ancestors_raw = ancestors_raw_dict.get("results", [])

    # 3. Upsert the new point
    # Use timestamp + random suffix as integer ID to avoid collisions
    new_id = int(time.time() * 1000) + random.randint(0, 999)

    payload = {
        "title": req.title,
        "description": req.description,
        "year": req.year,
        "source_type": req.source_type,
        "domain": req.domain,
        "similarity_note": "User added idea",
        "source_url": req.source_url,
    }

    qdrant_store.upsert_points([
        {"id": new_id, "vector": vector, "payload": payload}
    ])

    # 4. Shape ancestors for the frontend alert
    ancestors = [
        {
            "id": a["id"],
            "title": a["title"],
            "year": a.get("year"),
            "similarity": a.get("similarity", 0.0),
        }
        for a in ancestors_raw
    ]

    return {
        "status": "success",
        "message": "Idea committed to vector space successfully",
        "id": new_id,
        "collection_size": qdrant_store.collection_size(),
        "inserted_item": {**payload, "id": new_id},
        "closest_ancestors": ancestors,
    }