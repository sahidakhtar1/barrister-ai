import os
import json
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import joblib

torch.set_num_threads(2)

from sentence_transformers import CrossEncoder

from sklearn.preprocessing import MinMaxScaler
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

hybrid = json.loads(
    (DATA / "hybrid_scores.json").read_text(
        encoding="utf-8"
    )
)

validation_ids = splits["validation"]
test_ids = splits["test"]

ids = validation_ids + test_ids

yv = np.array([
    labels[pid] for pid in validation_ids
])

yt = np.array([
    labels[pid] for pid in test_ids
])

print("Loading Cross-Encoder...", flush=True)

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu",
    max_length=512
)

inputs = [
    (
        pairs[pid]["query"],
        (pairs[pid]["title"] or "") + "\n"
        + pairs[pid]["judgment_text"][:4000]
    )
    for pid in ids
]

print(
    f"Scoring {len(inputs)} evaluation pairs...",
    flush=True
)

raw_scores = np.asarray(
    model.predict(
        inputs,
        batch_size=8,
        show_progress_bar=True
    )
).ravel()

assert len(raw_scores) == len(ids)
assert np.isfinite(raw_scores).all()

n = len(validation_ids)

cv_raw = raw_scores[:n]
ct_raw = raw_scores[n:]

hv_raw = np.array([
    hybrid[pid] for pid in validation_ids
])

ht_raw = np.array([
    hybrid[pid] for pid in test_ids
])

# Normalize using validation data only.

cross_scaler = MinMaxScaler(clip=True)
hybrid_scaler = MinMaxScaler(clip=True)

cv = cross_scaler.fit_transform(
    cv_raw.reshape(-1,1)
).ravel()

ct = cross_scaler.transform(
    ct_raw.reshape(-1,1)
).ravel()

hv = hybrid_scaler.fit_transform(
    hv_raw.reshape(-1,1)
).ravel()

ht = hybrid_scaler.transform(
    ht_raw.reshape(-1,1)
).ravel()

def optimize_threshold(scores):

    thresholds = np.unique(np.concatenate([
        scores,
        [np.nextafter(scores.max(), np.inf)]
    ]))

    return float(max(
        thresholds,
        key=lambda t: f1_score(
            yv,
            scores >= t,
            zero_division=0
        )
    ))

def evaluate(scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(yt, predictions)
        ),
        "precision": float(
            precision_score(
                yt, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                yt, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                yt, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(yt, scores)
        ),
        "average_precision": float(
            average_precision_score(yt, scores)
        ),
        "confusion_matrix": confusion_matrix(
            yt, predictions, labels=[0,1]
        ).tolist()
    }

# Experiment A: Standalone Cross-Encoder.

cross_threshold = optimize_threshold(cv_raw)

cross_results = evaluate(
    ct_raw, cross_threshold
)

# Experiment B: Hybrid + Cross-Encoder.

print(
    "Optimizing Cross-Encoder fusion...",
    flush=True
)

experiments = []

for weight in np.linspace(0, 1, 21):

    combined = weight * cv + (1-weight) * hv

    threshold = optimize_threshold(combined)

    experiments.append({
        "cross_encoder_weight": float(weight),
        "hybrid_weight": float(1-weight),
        "threshold": threshold,
        "validation_f1": float(
            f1_score(
                yv,
                combined >= threshold,
                zero_division=0
            )
        ),
        "validation_roc_auc": float(
            roc_auc_score(yv, combined)
        )
    })

best = max(
    experiments,
    key=lambda x: (
        x["validation_f1"],
        x["validation_roc_auc"]
    )
)

w = best["cross_encoder_weight"]

final_scores = w * ct + (1-w) * ht

final_threshold = best["threshold"]

final_results = evaluate(
    final_scores, final_threshold
)

def save_predictions(filename, scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    records = [
        {
            "pair_id": pid,
            "query_id": pairs[pid]["query_id"],
            "case_id": pairs[pid]["case_id"],
            "actual": int(actual),
            "predicted": int(pred),
            "score": float(score)
        }
        for pid, actual, pred, score in zip(
            test_ids, yt, predictions, scores
        )
    ]

    (DATA / filename).write_text(
        json.dumps(records, indent=2),
        encoding="utf-8"
    )

save_predictions(
    "cross_encoder_test_predictions.json",
    ct_raw,
    cross_threshold
)

save_predictions(
    "reranked_test_predictions.json",
    final_scores,
    final_threshold
)

(DATA / "cross_encoder_scores.json").write_text(
    json.dumps({
        pid: float(score)
        for pid, score in zip(ids, raw_scores)
    }, indent=2),
    encoding="utf-8"
)

joblib.dump({
    "cross_scaler": cross_scaler,
    "hybrid_scaler": hybrid_scaler,
    "cross_encoder_weight": w,
    "hybrid_weight": 1-w,
    "threshold": final_threshold
}, DATA / "reranker_configuration.joblib")

report = {
    "milestone": "M13.7",
    "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "evaluation_type": "Fixed candidate pair scoring",
    "label_source": "Provisional Gemini labels",
    "human_verified_labels": 0,
    "validation_pairs": len(validation_ids),
    "test_pairs": len(test_ids),
    "standalone_cross_encoder": {
        "threshold": cross_threshold,
        "test_metrics": cross_results
    },
    "hybrid_cross_encoder": {
        "optimal_configuration": best,
        "both_models_used": bool(0 < w < 1),
        "test_metrics": final_results
    },
    "validation_experiments": experiments,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/m13_step7_reranker_evaluation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== OPTIMAL CONFIGURATION ===")
print(json.dumps(best, indent=2))

for title, result in [
    ("STANDALONE CROSS-ENCODER", cross_results),
    ("HYBRID + CROSS-ENCODER", final_results)
]:

    print(f"\n=== {title} ===")

    for name in [
        "accuracy", "precision", "recall",
        "f1", "roc_auc", "average_precision"
    ]:
        print(
            f"{name.upper():20s}: "
            f"{result[name]*100:.2f}%"
        )

    print("Confusion matrix:")
    print(result["confusion_matrix"])

print("\nM13.7 CROSS-ENCODER EVALUATION COMPLETED")
