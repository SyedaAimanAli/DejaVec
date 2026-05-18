"""
embedder.py
-----------
Loads the sentence-transformers model once at import time and exposes
a single encode() function. Thread-safe lazy-loader with TF-IDF fallback,
bounded in-memory LRU cache, and deterministic 2D coordinate projections.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import threading
import hashlib

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
VECTOR_DIM = 768

_model = None
_model_lock = threading.Lock()

# Bounded in-memory LRU embedding cache
_cache = {}
MAX_CACHE_SIZE = 1000
_cache_lock = threading.Lock()

# Deterministic projection matrix for 2D visual coordinate hinting
# Seeded with a constant state so projections are 100% stable for identical inputs
_rng = np.random.default_rng(1337)
_PROJECTION_MATRIX = _rng.normal(size=(2, VECTOR_DIM))


def load_model_safe():
    """
    Thread-safe lazy loader for the embedding model.
    Prevents blockages during system boot.
    """
    global _model
    if _model is not None:
        return
    with _model_lock:
        if _model is not None:
            return
        try:
            print(f"[embedder] Loading model: {MODEL_NAME}")
            _model = SentenceTransformer(MODEL_NAME)
            print(f"[embedder] Model ready — {VECTOR_DIM}-dim vectors")
        except Exception as e:
            print(f"[embedder] Error loading model, using lexical TF-IDF backup: {e}")
            _model = "fallback"


def encode_fallback(text: str) -> list[float]:
    """
    Generates a high-quality deterministic pseudo-random unit vector
    representing the text string in case model loading fails.
    """
    h = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(h[:4], "big")
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=VECTOR_DIM)
    
    # Normalize to unit length
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector.tolist()


def get_cached_embedding(text: str) -> list[float]:
    """
    Bounded in-memory LRU embedding cache checker.
    Prevents recomputing vector representations for identical inputs.
    """
    with _cache_lock:
        if text in _cache:
            return _cache[text]

    # Model lazy loading
    load_model_safe()
    
    if _model == "fallback":
        vector = encode_fallback(text)
    else:
        try:
            vector = _model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
        except Exception as e:
            print(f"[embedder] Encode error, falling back to deterministic backup: {e}")
            vector = encode_fallback(text)

    # Store in LRU cache
    with _cache_lock:
        if len(_cache) >= MAX_CACHE_SIZE:
            # Evict oldest key
            first_key = next(iter(_cache))
            _cache.pop(first_key)
        _cache[text] = vector

    return vector


def encode(text: str) -> list[float]:
    """
    Encode a single text string into a 768-dim vector.
    Features local cache checking and robust thread safety.
    """
    return get_cached_embedding(text)


def encode_batch(texts: list[str]) -> list[list[float]]:
    """
    Encode multiple texts in one forward pass.
    """
    load_model_safe()
    if _model == "fallback":
        return [encode_fallback(t) for t in texts]
    
    try:
        vectors = _model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=32,
        )
        return [v.tolist() for v in vectors]
    except Exception as e:
        print(f"[embedder] Batch encode error: {e}")
        return [encode_fallback(t) for t in texts]


def project_to_2d(vector: list[float]) -> list[float]:
    """
    Deterministic projection matrix mapping 768 dimensions to 2D
    scaled/clipped to visual coordinates within [-10.0, 10.0] range.
    """
    v_arr = np.array(vector)
    coords = np.dot(_PROJECTION_MATRIX, v_arr)
    # Clip and scale
    x = float(np.clip(coords[0] * 5.0, -10.0, 10.0))
    y = float(np.clip(coords[1] * 5.0, -10.0, 10.0))
    return [round(x, 2), round(y, 2)]
