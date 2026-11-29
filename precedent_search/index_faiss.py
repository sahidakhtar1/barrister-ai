import json
import time
import hashlib
from pathlib import Path

import faiss
import numpy as np

print("=== M9 FAISS HNSW INDEXING ===", flush=True)

faiss.omp_set_num_threads(2)

DATA = Path("data/precedent_embeddings")
OUTPUT = Path("data/precedent_index")

OUTPUT.mkdir(parents=True, exist_ok=True)

print("\nSTEP 1: Loading existing embeddings...", flush=True)

vectors = np.ascontiguousarray(
    np.load(DATA / "embeddings.npy"),
    dtype=np.float32
)

metadata = json.loads(
    (DATA / "metadata.json").read_text(
        encoding="utf-8"
    )
)

assert vectors.shape == (10000, 384)
assert len(vectors) == len(metadata)
assert np.isfinite(vectors).all()
assert len({m["chunk_id"] for m in metadata}) == len(vectors)

faiss.normalize_L2(vectors)

count, dimensions = vectors.shape

print("Vectors:", count)
print("Dimensions:", dimensions)

print("\nSTEP 2: Building HNSW index...", flush=True)

start = time.perf_counter()

index = faiss.IndexHNSWFlat(
    dimensions,
    32,
    faiss.METRIC_INNER_PRODUCT
)

index.hnsw.efConstruction = 100
index.hnsw.efSearch = 128

index.add(vectors)

build_seconds = time.perf_counter() - start

print("Indexed vectors:", index.ntotal)
print("Build time:", round(build_seconds, 2), "seconds")

assert index.ntotal == count

print("\nSTEP 3: Building exact-search baseline...", flush=True)

exact_index = faiss.IndexFlatIP(dimensions)
exact_index.add(vectors)

print("\nSTEP 4: Benchmarking ANN against exact search...", flush=True)

rng = np.random.default_rng(42)

sample_ids = rng.choice(
    count,
    size=100,
    replace=False
)

queries = np.ascontiguousarray(
    vectors[sample_ids].copy()
)

K = 10

# Warm up both indexes
index.search(queries[:5], K)
exact_index.search(queries[:5], K)

start = time.perf_counter()

ann_scores, ann_ids = index.search(queries, K)

ann_ms = (
    time.perf_counter() - start
) * 1000

start = time.perf_counter()

exact_scores, exact_ids = exact_index.search(
    queries, K
)

exact_ms = (
    time.perf_counter() - start
) * 1000

recalls = []

for approximate, exact in zip(ann_ids, exact_ids):

    recall = len(
        set(approximate) & set(exact)
    ) / K

    recalls.append(recall)

mean_recall = float(np.mean(recalls))

self_matches = sum(
    int(sample_id in results)
    for sample_id, results
    in zip(sample_ids, ann_ids)
)

print("Test queries:", len(queries))
print("ANN Recall@10:", round(mean_recall, 4))
print("Self matches:", self_matches, "/ 100")
print("ANN batch latency:", round(ann_ms, 2), "ms")
print("Exact batch latency:", round(exact_ms, 2), "ms")

print("\nSTEP 5: Saving persistent HNSW index...", flush=True)

index_path = OUTPUT / "precedent_hnsw.faiss"

faiss.write_index(
    index,
    str(index_path)
)

metadata_path = OUTPUT / "metadata.json"

metadata_path.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nSTEP 6: Reloading and validating saved index...", flush=True)

loaded = faiss.read_index(
    str(index_path)
)

loaded.hnsw.efSearch = 128

assert loaded.ntotal == count
assert loaded.d == dimensions

reload_scores, reload_ids = loaded.search(
    queries, K
)

assert np.array_equal(ann_ids, reload_ids)

index_size_mb = (
    index_path.stat().st_size / 1024**2
)

checks = {
    "vector_count_correct": loaded.ntotal == 10000,
    "dimensions_correct": loaded.d == 384,
    "hnsw_index_created": isinstance(
        loaded, faiss.IndexHNSWFlat
    ),
    "index_persistence_verified": True,
    "ann_recall_target_met": mean_recall >= 0.90
}

report = {
    "technology": "FAISS",
    "faiss_version": faiss.__version__,
    "index_type": "IndexHNSWFlat",
    "vector_count": count,
    "dimensions": dimensions,
    "similarity": "cosine via normalized inner product",
    "hnsw_m": 32,
    "ef_construction": 100,
    "ef_search": 128,
    "build_seconds": round(build_seconds, 2),
    "index_size_mb": round(index_size_mb, 2),
    "benchmark_queries": len(queries),
    "benchmark_type": "stored-vector queries",
    "ann_recall_at_10": mean_recall,
    "ann_batch_latency_ms": round(ann_ms, 4),
    "exact_batch_latency_ms": round(exact_ms, 4),
    "ann_mean_ms_per_query": round(
        ann_ms / len(queries), 4
    ),
    "exact_mean_ms_per_query": round(
        exact_ms / len(queries), 4
    ),
    "self_matches": int(self_matches),
    "metadata_sha256": hashlib.sha256(
        metadata_path.read_bytes()
    ).hexdigest(),
    "checks": checks,
    "all_checks_passed": all(checks.values())
}

Path("reports").mkdir(exist_ok=True)

Path("reports/m9_faiss_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== M9 FINAL REPORT ===")
print(json.dumps(report, indent=2))

if all(checks.values()):
    print("\nM9 FAISS HNSW COMPLETED")
else:
    print("\nM9 REQUIRES ATTENTION")
    raise SystemExit(1)
