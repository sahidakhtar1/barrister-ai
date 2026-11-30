import json
import time
import getpass
from pathlib import Path

print("Starting M8 embedding pipeline...", flush=True)

import numpy as np
import psycopg
import torch

torch.set_num_threads(2)

from sentence_transformers import SentenceTransformer

OUTPUT = Path("data/precedent_embeddings")
OUTPUT.mkdir(parents=True, exist_ok=True)

LIMIT = 10000
BATCH_SIZE = 32

password = getpass.getpass("PostgreSQL password: ")

print("Connecting to PostgreSQL...", flush=True)

with psycopg.connect(
    host="localhost",
    port=5432,
    dbname="barrister_precedent",
    user="postgres",
    password=password
) as conn:

    with conn.cursor() as cur:

        print("Selecting diverse judgment records...", flush=True)

        cur.execute("""
            WITH selected AS (
                SELECT DISTINCT ON (j.case_id)
                    c.chunk_id,
                    c.case_id,
                    c.text,
                    j.title,
                    j.year,
                    j.court,
                    j.case_number,
                    j.decision_date
                FROM judgment_chunks c
                JOIN judgments j
                    ON c.case_id = j.case_id
                WHERE LENGTH(c.text) >= 200
                ORDER BY j.case_id,
                         c.chunk_index NULLS LAST,
                         c.chunk_id
            )
            SELECT *
            FROM selected
            ORDER BY md5(case_id)
            LIMIT %s
        """, (LIMIT,))

        rows = cur.fetchall()

print("Selected records:", len(rows), flush=True)

if not rows:
    raise RuntimeError("No judgment records found")

print("Loading Transformer model...", flush=True)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Model ready", flush=True)

texts = []
metadata = []

for row in rows:

    chunk_id, case_id, text, title, year, court, \
        case_number, decision_date = row

    content = f"{title or ''}\n{text}"

    texts.append(content)

    metadata.append({
        "chunk_id": chunk_id,
        "case_id": case_id,
        "title": title,
        "year": year,
        "court": court,
        "case_number": case_number,
        "decision_date": decision_date
    })

print("Generating embeddings...", flush=True)

start = time.time()

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype(np.float32)

elapsed = time.time() - start

if not np.isfinite(embeddings).all():
    raise RuntimeError("Invalid embedding values detected")

assert embeddings.shape == (len(rows), 384)

np.save(
    OUTPUT / "embeddings.npy",
    embeddings
)

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2, default=str),
    encoding="utf-8"
)

query = "Cheque dishonour under Section 138 of Negotiable Instruments Act"

query_vector = model.encode(
    [query],
    normalize_embeddings=True
)[0]

scores = embeddings @ query_vector

top_indices = np.argsort(scores)[::-1][:5]

print("\n=== SEMANTIC SEARCH TEST ===")

for rank, idx in enumerate(top_indices, 1):

    print(
        f"\nRank {rank} | "
        f"Similarity: {scores[idx]:.4f}"
    )

    print("Case:", metadata[idx]["title"])
    print("Year:", metadata[idx]["year"])
    print("Case ID:", metadata[idx]["case_id"])
    print("Extract:", rows[idx][2][:300])

report = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "device": "cpu",
    "embedding_count": len(embeddings),
    "embedding_dimension": embeddings.shape[1],
    "unique_cases": len(set(m["case_id"] for m in metadata)),
    "normalized": True,
    "elapsed_seconds": round(elapsed, 2),
    "vectors_size_mb": round(embeddings.nbytes / 1024**2, 2),
    "semantic_test_query": query,
    "semantic_test_results": [
        {
            "case_id": metadata[i]["case_id"],
            "title": metadata[i]["title"],
            "similarity": float(scores[i])
        }
        for i in top_indices
    ]
}

Path("reports").mkdir(exist_ok=True)

Path("reports/m8_embeddings_report.json").write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print("\n=== M8 EMBEDDING REPORT ===")
print(json.dumps(report, indent=2, default=str))

print("\nM8 EMBEDDING GENERATION COMPLETED")
