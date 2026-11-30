import os
import json
import time
import re
import random
import getpass
from pathlib import Path
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import psycopg
from psycopg.rows import dict_row
import numpy as np
import faiss
import torch

torch.set_num_threads(2)
faiss.omp_set_num_threads(2)

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evaluation"

random.seed(42)
start = time.perf_counter()

queries = json.loads(
    (OUT / "evaluation_queries.json").read_text(
        encoding="utf-8"
    )
)

password = getpass.getpass("PostgreSQL password: ")

print("Connecting to PostgreSQL...", flush=True)

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname="barrister_precedent",
    user="postgres",
    password=password,
    row_factory=dict_row,
    autocommit=True
)

print("Loading FAISS index...", flush=True)

index = faiss.read_index(
    str(ROOT / "data/precedent_index/precedent_hnsw.faiss")
)

metadata = json.loads(
    (ROOT / "data/precedent_index/metadata.json").read_text(
        encoding="utf-8"
    )
)

assert index.ntotal == len(metadata)

print("Loading transformer model...", flush=True)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Generating all query embeddings...", flush=True)

vectors = model.encode(
    [q["query"] for q in queries],
    normalize_embeddings=True,
    show_progress_bar=True,
    batch_size=8
).astype("float32")

scores, positions = index.search(vectors, 50)

print("Preparing random judgment pool...", flush=True)

with conn.cursor() as cur:
    cur.execute("""
        SELECT chunk_id, case_id
        FROM judgment_chunks
        WHERE length(text) >= 200
        ORDER BY md5(chunk_id)
        LIMIT 3000
    """)
    random_pool = cur.fetchall()

stopwords = {
    "what", "when", "how", "can", "does", "the",
    "is", "are", "of", "in", "a", "an", "for",
    "to", "be", "by", "under", "and", "on",
    "do", "from", "have", "has", "with"
}

pairs = []
timeouts = []

def fetch_details(chunk_ids):
    if not chunk_ids:
        return {}

    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                c.chunk_id,
                c.case_id,
                c.text,
                j.title,
                j.court,
                j.year,
                j.case_number
            FROM judgment_chunks c
            JOIN judgments j ON j.case_id = c.case_id
            WHERE c.chunk_id = ANY(%s)
        """, (chunk_ids,))

        return {
            row["chunk_id"]: row
            for row in cur.fetchall()
        }

for i, query in enumerate(queries):

    qid = query["query_id"]
    text = query["query"]

    print(
        f"[{i+1}/{len(queries)}] {qid}: {text}",
        flush=True
    )

    selected = []
    seen_cases = set()

    def add_candidate(chunk_id, case_id, source):
        if case_id in seen_cases:
            return False

        seen_cases.add(case_id)

        selected.append({
            "chunk_id": chunk_id,
            "case_id": case_id,
            "candidate_source": source
        })

        return True

    # 1. Semantic candidates

    semantic_count = 0

    for pos in positions[i]:
        if pos < 0:
            continue

        item = metadata[int(pos)]

        if add_candidate(
            item["chunk_id"],
            item["case_id"],
            "semantic"
        ):
            semantic_count += 1

        if semantic_count >= 8:
            break

    # 2. Bounded keyword candidates

    terms = list(dict.fromkeys(
        word for word in re.findall(
            r"[a-z0-9]+", text.lower()
        )
        if word not in stopwords and len(word) >= 3
    ))

    keyword_count = 0

    # Try narrower keyword combinations first.

    combinations = []

    if len(terms) >= 3:
        combinations.append(" & ".join(terms[:3]))

    if len(terms) >= 2:
        combinations.append(" & ".join(terms[-2:]))

    if terms:
        combinations.append(" | ".join(terms[:5]))

    for expression in combinations:

        try:
            with conn.cursor() as cur:

                cur.execute(
                    "SET statement_timeout = '8000ms'"
                )

                cur.execute("""
                    SELECT chunk_id, case_id
                    FROM judgment_chunks
                    WHERE to_tsvector('english', text)
                          @@ to_tsquery('english', %s)
                    AND length(text) >= 200
                    LIMIT 60
                """, (expression,))

                candidates = cur.fetchall()

        except psycopg.errors.QueryCanceled:
            timeouts.append(qid)
            print("Keyword timeout; trying fallback.",
                  flush=True)
            continue

        finally:
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = 0")

        for item in candidates:

            if add_candidate(
                item["chunk_id"],
                item["case_id"],
                "keyword"
            ):
                keyword_count += 1

            if keyword_count >= 8:
                break

        if keyword_count >= 8:
            break

    # 3. Random candidates and shortage fallback

    for item in random.sample(
        random_pool,
        min(100, len(random_pool))
    ):

        if len(selected) >= 20:
            break

        add_candidate(
            item["chunk_id"],
            item["case_id"],
            "random"
        )

    details = fetch_details(
        [item["chunk_id"] for item in selected]
    )

    for item in selected:

        row = details.get(item["chunk_id"])

        if not row:
            continue

        pairs.append({
            "pair_id": f"P{len(pairs)+1:05d}",
            "query_id": qid,
            "domain": query["domain"],
            "query": text,
            "case_id": row["case_id"],
            "chunk_id": row["chunk_id"],
            "title": row["title"],
            "court": row["court"],
            "year": row["year"],
            "case_number": row["case_number"],
            "judgment_text": row["text"],
            "candidate_source": item["candidate_source"],
            "relevance_label": None
        })

    # Save incremental progress.

    (OUT / "candidate_pairs.json").write_text(
        json.dumps(
            pairs,
            ensure_ascii=False,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print(
        f"Candidates: {len(selected)} | "
        f"Total pairs: {len(pairs)}",
        flush=True
    )

conn.close()

report = {
    "milestone": "M13.2",
    "total_queries": len(queries),
    "total_pairs": len(pairs),
    "unique_cases": len({
        p["case_id"] for p in pairs
    }),
    "unique_chunks": len({
        p["chunk_id"] for p in pairs
    }),
    "candidate_sources": dict(Counter(
        p["candidate_source"] for p in pairs
    )),
    "pairs_per_domain": dict(Counter(
        p["domain"] for p in pairs
    )),
    "keyword_timeout_count": len(timeouts),
    "queries_with_keyword_timeouts": sorted(set(timeouts)),
    "labelled_pairs": 0,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/m13_step2_candidates.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("\nM13.2 CANDIDATE EXTRACTION COMPLETED")
