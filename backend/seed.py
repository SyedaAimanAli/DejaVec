"""
seed.py
-------
One-time data ingestion script for DéjàVec.

Takes raw JSON ideas (without embeddings), converts them into vectors,
and uploads them into Qdrant in batches.

This script is safe to rerun — it overwrites existing points with same IDs.
"""

import json
import os
from tqdm import tqdm

import embedder
import qdrant_store

DATA_PATH = os.path.join(os.path.dirname(__file__), "ideas.json")

def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def build_points(data):
    """
    Convert raw ideas → Qdrant points with embeddings.
    """

    points = []

    for idx, item in enumerate(tqdm(data, desc="Embedding ideas")):
        text = item["title"] + ". " + item["description"]

        vector = embedder.encode(text)

        points.append({
            "id": idx,
            "vector": vector,
            "payload": {
                "title": item["title"],
                "description": item["description"],
                "year": item.get("year"),
                "source_type": item.get("source_type"),
                "domain": item.get("domain"),
                "similarity_note": item.get("similarity_note"),
                "source_url": item.get("source_url"),
            }
        })

    return points


def main():
    print("[seed] Loading data...")
    data = load_data()

    print("[seed] Ensuring collection exists...")
    qdrant_store.ensure_collection()

    print("[seed] Building embeddings + points...")
    points = build_points(data)

    print(f"[seed] Uploading {len(points)} points to Qdrant...")
    qdrant_store.upsert_points(points)

    print("[seed] Creating payload indexes...")
    qdrant_store.ensure_collection()

    print("[seed] Done.")

if __name__ == "__main__":
    main()
