import json
import time
from pathlib import Path

import numpy as np
import joblib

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

semantic = json.loads(
    (DATA / "semantic_scores.json").read_text(
        encoding="utf-8"
    )
)

print("Loading trained ML classifier...", flush=True)

bundle = joblib.load(
    DATA / "relevance_classifier.joblib"
)

vectorizer = bundle["vectorizer"]
classifier = bundle["classifier"]

def ml_scores(ids):

    rows = [pairs[pid] for pid in ids]

    q = vectorizer.transform(
        [r["query"] for r in rows]
    )

    d = vectorizer.transform([
        (r["title"] or "") + "\n"
        + r["judgment_text"][:4000]
        for r in rows
    ])

    similarity = np.asarray(
        q.multiply(d).sum(axis=1)
    ).ravel()

    shared_terms = np.asarray(
        (q > 0).multiply(d > 0).sum(axis=1)
    ).ravel()

    query_terms = np.asarray(
        (q > 0).sum(axis=1)
    ).ravel()

    coverage = shared_terms / np.maximum(
        query_terms, 1
    )

    X = np.column_stack([
        similarity,
        coverage,
        np.log1p(shared_terms)
    ])

    return classifier.predict_proba(X)[:, 1]

validation_ids = splits["validation"]
test_ids = splits["test"]

y_validation = np.array([
    labels[pid] for pid in validation_ids
])

y_test = np.array([
    labels[pid] for pid in test_ids
])

ml_validation = ml_scores(validation_ids)
ml_test = ml_scores(test_ids)

semantic_validation = np.array([
    semantic[pid] for pid in validation_ids
])

semantic_test = np.array([
    semantic[pid] for pid in test_ids
])

# Fit normalization on validation data only.

ml_scaler = MinMaxScaler(clip=True)
semantic_scaler = MinMaxScaler(clip=True)

mv = ml_scaler.fit_transform(
    ml_validation.reshape(-1, 1)
).ravel()

sv = semantic_scaler.fit_transform(
    semantic_validation.reshape(-1, 1)
).ravel()

mt = ml_scaler.transform(
    ml_test.reshape(-1, 1)
).ravel()

st = semantic_scaler.transform(
    semantic_test.reshape(-1, 1)
).ravel()

print("Optimizing hybrid weights...", flush=True)

best = None
experiments = []

# Include standalone endpoints for comparison.

for weight in np.linspace(0, 1, 21):

    combined = weight * mv + (1 - weight) * sv

    thresholds = np.unique(np.concatenate([
        combined,
        [np.nextafter(combined.max(), np.inf)]
    ]))

    best_threshold = float(max(
        thresholds,
        key=lambda t: f1_score(
            y_validation,
            combined >= t,
            zero_division=0
        )
    ))

    pred = (combined >= best_threshold).astype(int)

    experiment = {
        "ml_weight": float(weight),
        "semantic_weight": float(1-weight),
        "threshold": best_threshold,
        "validation_f1": float(
            f1_score(
                y_validation, pred, zero_division=0
            )
        ),
        "validation_roc_auc": float(
            roc_auc_score(y_validation, combined)
        )
    }

    experiments.append(experiment)

    if best is None or (
        experiment["validation_f1"],
        experiment["validation_roc_auc"]
    ) > (
        best["validation_f1"],
        best["validation_roc_auc"]
    ):
        best = experiment

print("\nOptimal validation configuration:")
print(json.dumps(best, indent=2))

w = best["ml_weight"]
threshold = best["threshold"]

validation_scores = w * mv + (1-w) * sv
test_scores = w * mt + (1-w) * st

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
        validation_ids, validation_scores
    )
}

all_scores.update({
    pid: float(score)
    for pid, score in zip(
        test_ids, test_scores
    )
})

(DATA / "hybrid_scores.json").write_text(
    json.dumps(all_scores, indent=2),
    encoding="utf-8"
)

test_predictions = [
    {
        "pair_id": pid,
        "query_id": pairs[pid]["query_id"],
        "case_id": pairs[pid]["case_id"],
        "actual": int(actual),
        "predicted": int(pred),
        "score": float(score)
    }
    for pid, actual, pred, score in zip(
        test_ids, y_test, predictions, test_scores
    )
]

(DATA / "hybrid_test_predictions.json").write_text(
    json.dumps(test_predictions, indent=2),
    encoding="utf-8"
)

joblib.dump({
    "ml_scaler": ml_scaler,
    "semantic_scaler": semantic_scaler,
    "ml_weight": w,
    "semantic_weight": 1-w,
    "threshold": threshold
}, DATA / "hybrid_configuration.joblib")

report = {
    "milestone": "M13.6",
    "model": "ML + Transformer weighted score fusion",
    "evaluation_type": "Fixed candidate pair classification",
    "label_source": "Provisional Gemini labels",
    "human_verified_labels": 0,
    "validation_pairs": len(validation_ids),
    "test_pairs": len(test_ids),
    "weight_configurations_tested": len(experiments),
    "optimal_configuration": best,
    "both_models_used": bool(0 < w < 1),
    "validation_experiments": experiments,
    "test_metrics": results,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/m13_step6_hybrid_evaluation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== HYBRID MODEL RESULTS ===")

print(f"ML weight       : {w*100:.0f}%")
print(f"Semantic weight : {(1-w)*100:.0f}%")
print(f"Threshold       : {threshold:.4f}")

for name in [
    "accuracy", "precision", "recall",
    "f1", "roc_auc", "average_precision"
]:
    print(f"{name.upper():20s}: {results[name]*100:.2f}%")

print("\nConfusion matrix:")
print(results["confusion_matrix"])

print("\nM13.6 HYBRID EVALUATION COMPLETED")
