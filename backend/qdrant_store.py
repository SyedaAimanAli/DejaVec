"""
qdrant_store.py
---------------
Thin wrapper around the official qdrant-client library.
Handles connection, collection management, and search logic.

Qdrant runs locally via Docker:
  docker run -d -p 6333:6333 --name qdrant qdrant/qdrant

REST API on port 6333. The Python client talks to this via HTTP.
"""

import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
    PayloadSchemaType,
)

# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION  = "ideas"
VECTOR_DIM  = 768      # must match embedder.py
# ─────────────────────────────────────────────────────────────────────────────

import urllib.request
import urllib.error

_client = None

def get_client() -> QdrantClient:
    global _client
    if _client is None:
        try:
            # Quick health check to see if remote Qdrant is running
            with urllib.request.urlopen(f"{QDRANT_URL}/health", timeout=1.0) as response:
                if response.status == 200:
                    print(f"[qdrant] Connected to remote Qdrant server at {QDRANT_URL}")
                    _client = QdrantClient(url=QDRANT_URL)
                else:
                    raise ConnectionError()
        except Exception:
            db_path = os.path.join(os.path.dirname(__file__), "qdrant_db")
            print(f"[qdrant] Remote server offline. Falling back to local database path: {db_path}")
            _client = QdrantClient(path=db_path)
    return _client


def ensure_collection() -> None:
    """
    Creates the 'ideas' collection if it doesn't already exist.
    Safe to call on every startup — skips silently if present.

    Vector config:
      - size=768 matches all-mpnet-base-v2 output
      - COSINE distance: we care about direction (semantic angle),
        not magnitude — cosine is correct for normalised sentence embeddings
    """
    client = get_client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"[qdrant] Created collection '{COLLECTION}'")

        # Index payload fields we filter on — without this, filters work
        # but scan every point. With indexes, filtering is O(log n).
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name="source_type",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name="year",
            field_schema=PayloadSchemaType.INTEGER,
        )
        print(f"[qdrant] Payload indexes created on 'source_type' and 'year'")
    else:
        print(f"[qdrant] Collection '{COLLECTION}' already exists")


def upsert_points(points: list[dict]) -> int:
    """
    Bulk upsert a list of pre-embedded points.

    Each dict in points must have:
      - id (int)
      - vector (list[float], len 768)
      - payload (dict with title, description, year, source_type, domain, similarity_note)

    Returns the count of points upserted.
    """
    client = get_client()
    structs = [
        PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
        for p in points
    ]

    # Upload in batches of 100 to avoid payload size limits
    batch_size = 100
    for i in range(0, len(structs), batch_size):
        batch = structs[i : i + batch_size]
        client.upsert(
            collection_name=COLLECTION,
            points=batch,
            wait=True,   # wait=True ensures data is committed before returning
        )
        print(f"[qdrant] Upserted points {i} – {i + len(batch)}")

    return len(structs)

import math
import re
import embedder

DOMAINS = [
    "software", "mobile", "social", "e-commerce", "HCI", 
    "psychology", "industrial", "engineering", "quantum physics", 
    "biotechnology", "consumer", "edtech", "urban planning"
]

DOMAIN_CLUSTERS = {
    "software": {"software", "mobile", "social", "e-commerce", "HCI"},
    "mobile": {"software", "mobile", "social", "HCI"},
    "social": {"software", "mobile", "social"},
    "e-commerce": {"software", "e-commerce"},
    "HCI": {"software", "mobile", "HCI"},
    "psychology": {"psychology", "biotechnology"},
    "industrial": {"industrial", "engineering"},
    "engineering": {"engineering", "industrial", "quantum physics", "biotechnology"},
    "quantum physics": {"quantum physics", "engineering"},
    "biotechnology": {"biotechnology", "psychology", "engineering"},
    "consumer": {"consumer", "e-commerce"},
    "edtech": {"edtech", "software"},
    "urban planning": {"urban planning", "industrial"}
}

DOMAIN_TO_CATEGORY = {
    "software": "Digital Systems & Software",
    "mobile": "Mobile & Ubiquitous Computing",
    "social": "Ephemeral Communication & Social Media",
    "e-commerce": "Collaborative Commerce & Logistics",
    "HCI": "Human-Computer Interaction (HCI)",
    "psychology": "Behavioral Sciences & Psychology",
    "industrial": "Industrial Systems & Organization",
    "engineering": "Advanced Applied Engineering",
    "quantum physics": "Advanced Physics & Quantum Science",
    "biotechnology": "Biotechnology & Lifesciences",
    "consumer": "Consumer Products & Startups",
    "edtech": "Education Technology & Adaptive Learning",
    "urban planning": "Social Architecture & Urban Planning"
}

_DOMAIN_VECTORS = {}

def get_domain_vectors():
    global _DOMAIN_VECTORS
    if not _DOMAIN_VECTORS:
        for d in DOMAINS:
            _DOMAIN_VECTORS[d] = embedder.encode(d)
    return _DOMAIN_VECTORS


def classify_domains(query_vector: list[float]) -> list[dict]:
    """
    Computes cosine similarity against pre-embedded centroids.
    Returns sorted list of domains with softmax confidence scores.
    """
    domain_vecs = get_domain_vectors()
    raw_scores = {}
    for d, d_vec in domain_vecs.items():
        dot_product = sum(q * dv for q, dv in zip(query_vector, d_vec))
        raw_scores[d] = dot_product
        
    # Standard softmax activation for confidence calibration (scaled up for contrast)
    exp_scores = {d: math.exp(score * 12.0) for d, score in raw_scores.items()}
    sum_exp = sum(exp_scores.values())
    
    sorted_domains = []
    for d in DOMAINS:
        conf = exp_scores[d] / sum_exp
        sorted_domains.append({
            "domain": d,
            "confidence": round(conf, 4)
        })
        
    sorted_domains.sort(key=lambda x: x["confidence"], reverse=True)
    return sorted_domains


def extract_year(text: str) -> int | None:
    """Extract a 4-digit year between 1900 and 2030 from text."""
    match = re.search(r'\b(19\d{2}|20[0-2]\d|2030)\b', text)
    return int(match.group(1)) if match else None


def generate_explanation_details(
    query_text: str,
    query_domain: str,
    hit_payload: dict,
    cosine_similarity: float
) -> dict:
    """
    Assembles a gorgeous, explainable, structured explanation JSON schema.
    """
    hit_domain = hit_payload.get("domain", "general")
    hit_year = hit_payload.get("year")
    
    # 1. Semantic Strength
    if cosine_similarity >= 0.85:
        strength = "high"
        reason = "exhibits an identical semantic fingerprint, suggesting a conceptual twin"
    elif cosine_similarity >= 0.70:
        strength = "medium"
        reason = "shows strong structural echoes of the same underlying mechanism"
    else:
        strength = "low"
        reason = "shares weak conceptual resonance with similar high-level principles"
        
    reasoning = [f"Semantic match strength classified as {strength}: {reason}."]

    # 2. Domain Overlap Calculation
    domain_overlap_score = 0.0
    if query_domain == hit_domain:
        domain_overlap_score = 1.0
        reasoning.append(f"Shares a direct domain focus in the '{query_domain}' ecosystem.")
    elif hit_domain in DOMAIN_CLUSTERS.get(query_domain, set()):
        domain_overlap_score = 0.5
        reasoning.append(f"Possesses high domain proximity (intersection of '{query_domain}' and '{hit_domain}').")
    else:
        reasoning.append(f"Crosses domain boundaries from query '{query_domain}' into target '{hit_domain}'.")

    # 3. Temporal Relationship
    query_year = extract_year(query_text)
    temporal_distance = 0
    if query_year and hit_year:
        temporal_distance = abs(query_year - hit_year)
        if query_year > hit_year:
            reasoning.append(f"Predates your target era by {temporal_distance} years (historical precursor).")
        elif query_year < hit_year:
            reasoning.append(f"Appeared {temporal_distance} years after your target era (future lineage).")
        else:
            reasoning.append("Occurred in the exact same target year.")
    elif hit_year:
        reasoning.append(f"Originates historically in the year {hit_year}.")

    # Summary sentence
    summary = f"This result matches due to a {reason}, which "
    if domain_overlap_score == 1.0:
        summary += f"shares a direct focus in '{query_domain}'"
    elif domain_overlap_score == 0.5:
        summary += f"has close domain overlap with '{query_domain}'"
    else:
        summary += f"crosses from '{query_domain}' into '{hit_domain}'"
        
    if temporal_distance > 0:
        summary += f", appearing {temporal_distance} years apart."
    else:
        summary += "."

    return {
        "summary": summary,
        "reasoning": reasoning,
        "domain_overlap_score": domain_overlap_score,
        "temporal_distance": temporal_distance,
        "semantic_strength": strength
    }


def search(
    query_text: str,
    query_vector: list[float],
    source_type: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 8,
) -> dict:
    """
    Run approximate nearest-neighbour search and compute hybrid scores.
    """
    client = get_client()

    # Zero-shot centroid intent category classification
    classified_domains = classify_domains(query_vector)
    predicted_domain = classified_domains[0]["domain"]
    intent_category = DOMAIN_TO_CATEGORY.get(predicted_domain, "General Technology")
    
    semantic_direction = (
        f"The query is semantically aligned with {predicted_domain}-centric innovations, "
        f"leaning towards {intent_category.lower()} concepts."
    )
    
    query_insights = {
        "projection_2d": embedder.project_to_2d(query_vector),
        "intent_category": intent_category,
        "semantic_direction": semantic_direction,
        "predicted_domains": classified_domains[:3]
    }

    # Build Qdrant filter
    conditions = []
    if source_type and source_type != "all":
        conditions.append(
            FieldCondition(key="source_type", match=MatchValue(value=source_type))
        )
    if year_from is not None or year_to is not None:
        conditions.append(
            FieldCondition(
                key="year",
                range=Range(gte=year_from, lte=year_to),
            )
        )
    query_filter = Filter(must=conditions) if conditions else None

    # Fetch top 50 points to ensure re-scoring depth
    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=50,
        with_payload=True,
    )

    query_year = extract_year(query_text)
    
    # Adaptive weights allocation (historical vs general)
    is_historical = query_year is not None or "historical" in query_text.lower() or "archive" in query_text.lower()
    if is_historical:
        w_s, w_t, w_d = 0.45, 0.40, 0.15
    else:
        w_s, w_t, w_d = 0.70, 0.15, 0.15

    scored_points = []
    for hit in results.points:
        payload = hit.payload or {}
        cosine_sim = hit.score
        
        # Log-Normal Cosine Scaling (prevents raw score domination)
        scaled_sim = math.log(1.0 + max(cosine_sim, 0.0))
        
        # Temporal proximity decay
        hit_year = payload.get("year")
        if query_year is not None and hit_year is not None:
            diff = abs(query_year - hit_year)
            temp_prox = 1.0 / (1.0 + diff / 25.0)
        else:
            temp_prox = 1.0
            
        # Domain proximity similarity
        hit_domain = payload.get("domain", "")
        if predicted_domain == hit_domain:
            dom_prox = 1.0
        elif hit_domain in DOMAIN_CLUSTERS.get(predicted_domain, set()):
            dom_prox = 0.5
        else:
            dom_prox = 0.0
            
        # Multi-variable hybrid scoring
        hybrid_score = (w_s * scaled_sim) + (w_t * temp_prox) + (w_d * dom_prox)
        
        # Concept confidence labels
        if cosine_sim >= 0.85:
            confidence_label = "Conceptual Twin"
        elif cosine_sim >= 0.70:
            confidence_label = "Strong Echo"
        else:
            confidence_label = "Weak Resonance"
            
        # Structured explanation payload
        explanation = generate_explanation_details(query_text, predicted_domain, payload, cosine_sim)
        
        scored_points.append({
            "id": hit.id,
            "title": payload.get("title", ""),
            "description": payload.get("description", ""),
            "year": hit_year,
            "source_type": payload.get("source_type", ""),
            "domain": hit_domain,
            "similarity": round(cosine_sim, 4),
            "score": round(hybrid_score, 4),
            "confidence_label": confidence_label,
            "explanation": explanation,
            "similarity_note": payload.get("similarity_note", ""),
            "source_url": payload.get("source_url")
        })

    # Stable deterministic tie-breaker sorting: hybrid score desc -> year desc -> domain asc
    scored_points.sort(
        key=lambda x: (
            -x["score"], 
            -(x["year"] if x["year"] is not None else -9999), 
            x["domain"]
        )
    )

    return {
        "query_insights": query_insights,
        "results": scored_points[:limit]
    }




def collection_size() -> int:
    """Returns the number of points currently in the collection."""
    client = get_client()
    info = client.get_collection(COLLECTION)
    return info.points_count
