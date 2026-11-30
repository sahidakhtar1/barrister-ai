import os
import json
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

from sentence_transformers import SentenceTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/evaluation"

start = time.perf_counter()

pairs = {
    p["pair_id"]: p
    for p in json.loads(
        (DATA / "candidate_pairs.json").read_text(
            encoding="utf-8"
        )
    )
}

labels = {
    p["pair_id"]: p["relevance_label"]
    for p in json.loads(
        (DATA / "labelled_pairs.json").read_text(
            encoding="utf-8"
        )
    )
}

splits = json.loads(
    (DATA / "evaluation_split.json").read_text(
        encoding="utf-8"
    )
)

print("Loading MiniLM transformer...", flush=True)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

ids = splits["validation"] + splits["test"]

query_texts = list(dict.fromkeys(
    pairs[pid]["query"] for pid in ids
))

documents = list(dict.fromkeys(
    (pairs[pid]["title"] or "") + "\n"
    + pairs[pid]["judgment_text"][:4000]
    for pid in ids
))

print("Encoding evaluation queries...", flush=True)

query_vectors = model.encode(
    query_texts,
    normalize_embeddings=True,
    batch_size=16,
    show_progress_bar=True
)

print("Encoding real judgment extracts...", flush=True)

document_vectors = model.encode(
    documents,
    normalize_embeddings=True,
    batch_size=16,
    show_progress_bar=True
)

qmap = dict(zip(query_texts, query_vectors))
dmap = dict(zip(documents, document_vectors))

def calculate_scores(pair_ids):

    scores = []

    for pid in pair_ids:

        row = pairs[pid]

        doc = (
            (row["title"] or "") + "\n"
            + row["judgment_text"][:4000]
        )

        scores.append(float(np.dot(
            qmap[row["query"]],
            dmap[doc]
        )))

    return np.array(scores)

validation_scores = calculate_scores(
    splits["validation"]
)

y_validation = np.array([
    labels[pid] for pid in splits["validation"]
])

thresholds = np.unique(np.concatenate([
    validation_scores,
    [np.nextafter(validation_scores.max(), np.inf)]
]))

threshold = float(max(
    thresholds,
    key=lambda t: f1_score(
        y_validation,
        validation_scores >= t,
        zero_division=0
    )
))

print(
    f"Validation threshold: {threshold:.4f}",
    flush=True
)

test_scores = calculate_scores(splits["test"])

y_test = np.array([
    labels[pid] for pid in splits["test"]
])

predictions = (
    test_scores >= threshold
).astype(int)

results = {
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision": float(
        precision_score(
            y_test, predictions, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_test, predictions, zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            y_test, predictions, zero_division=0
        )
    ),
    "roc_auc": float(
        roc_auc_score(y_test, test_scores)
    ),
    "average_precision": float(
        average_precision_score(y_test, test_scores)
    ),
    "confusion_matrix": confusion_matrix(
        y_test, predictions, labels=[0,1]
    ).tolist()
}

all_scores = {
    pid: float(score)
    for pid, score in zip(
        splits["validation"], validation_scores
    )
}

all_scores.update({
    pid: float(score)
    for pid, score in zip(
        splits["test"], test_scores
    )
})

(DATA / "semantic_scores.json").write_text(
    json.dumps(all_scores, indent=2),
    encoding="utf-8"
)

test_predictions = []

for pid, score, prediction in zip(
    splits["test"], test_scores, predictions
):

    test_predictions.append({
        "pair_id": pid,
        "query_id": pairs[pid]["query_id"],
        "case_id": pairs[pid]["case_id"],
        "actual": labels[pid],
        "predicted": int(prediction),
        "score": float(score)
    })

(DATA / "semantic_test_predictions.json").write_text(
    json.dumps(test_predictions, indent=2),
    encoding="utf-8"
)

report = {
    "milestone": "M13.5",
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_dimensions": 384,
    "similarity": "cosine",
    "evaluation_type": "Fixed candidate pair classification",
    "label_source": "Provisional Gemini labels",
    "human_verified_labels": 0,
    "validation_pairs": len(splits["validation"]),
    "test_pairs": len(splits["test"]),
    "classification_threshold": threshold,
    "threshold_selection": "Validation F1",
    "test_metrics": results,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/m13_step5_semantic_evaluation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))

print("\n=== SEMANTIC MODEL METRICS ===")

for name in [
    "accuracy", "precision", "recall",
    "f1", "roc_auc", "average_precision"
]:

    print(f"{name.upper():20s}: {results[name]*100:.2f}%")

print("\nM13.5 SEMANTIC EVALUATION COMPLETED")
