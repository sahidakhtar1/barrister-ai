import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/evaluation"

start = time.perf_counter()

print("Loading real judgment evaluation dataset...", flush=True)

pairs = json.loads(
    (DATA / "candidate_pairs.json").read_text(
        encoding="utf-8"
    )
)

labels = {
    x["pair_id"]: x
    for x in json.loads(
        (DATA / "labelled_pairs.json").read_text(
            encoding="utf-8"
        )
    )
}

rows = []

for pair in pairs:

    label = labels.get(pair["pair_id"], {})

    if label.get("relevance_label") not in (0, 1):
        continue

    rows.append({
        **pair,
        "label": label["relevance_label"]
    })

print(f"Labelled pairs: {len(rows)}", flush=True)
print(f"Class distribution: {Counter(r['label'] for r in rows)}")

# Split by query within each legal domain.
# Six training, two validation and two test queries.

rng = np.random.default_rng(42)

query_groups = {}

for row in rows:
    query_groups.setdefault(
        row["domain"], set()
    ).add(row["query_id"])

train_queries = set()
validation_queries = set()
test_queries = set()

for domain, ids in sorted(query_groups.items()):

    ids = sorted(ids)
    rng.shuffle(ids)

    train_queries.update(ids[:6])
    validation_queries.update(ids[6:8])
    test_queries.update(ids[8:])

test = [
    r for r in rows
    if r["query_id"] in test_queries
]

test_cases = {r["case_id"] for r in test}

validation = [
    r for r in rows
    if r["query_id"] in validation_queries
    and r["case_id"] not in test_cases
]

validation_cases = {
    r["case_id"] for r in validation
}

train = [
    r for r in rows
    if r["query_id"] in train_queries
    and r["case_id"] not in test_cases
    and r["case_id"] not in validation_cases
]

train_cases = {r["case_id"] for r in train}

assert not train_cases.intersection(test_cases)
assert not train_cases.intersection(validation_cases)
assert not validation_cases.intersection(test_cases)

assert not train_queries.intersection(test_queries)
assert not train_queries.intersection(validation_queries)
assert not validation_queries.intersection(test_queries)

def describe(dataset):

    return {
        "pairs": len(dataset),
        "queries": len({
            r["query_id"] for r in dataset
        }),
        "unique_cases": len({
            r["case_id"] for r in dataset
        }),
        "relevant": sum(
            r["label"] == 1 for r in dataset
        ),
        "not_relevant": sum(
            r["label"] == 0 for r in dataset
        )
    }

split_report = {
    "train": describe(train),
    "validation": describe(validation),
    "test": describe(test),
    "excluded_for_case_overlap":
        len(rows) - len(train) - len(validation) - len(test),
    "case_overlap": 0,
    "query_overlap": 0
}

print("\nDataset split:")
print(json.dumps(split_report, indent=2))

for name, dataset in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:

    if len({r["label"] for r in dataset}) != 2:
        raise ValueError(
            f"{name} requires both relevance classes"
        )

# Fit vocabulary exclusively on training data.

def document(row):

    return (
        (row.get("title") or "")
        + "\n"
        + row["judgment_text"][:4000]
    )

print("\nFitting TF-IDF on training data...", flush=True)

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=20000,
    min_df=2,
    sublinear_tf=True,
    norm="l2"
)

vectorizer.fit(
    [document(r) for r in train]
    + [r["query"] for r in train]
)

def features(dataset):

    q = vectorizer.transform(
        [r["query"] for r in dataset]
    )

    d = vectorizer.transform(
        [document(r) for r in dataset]
    )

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

    return np.column_stack([
        similarity,
        coverage,
        np.log1p(shared_terms)
    ])

X_train = features(train)
X_validation = features(validation)
X_test = features(test)

y_train = np.array([r["label"] for r in train])
y_validation = np.array([r["label"] for r in validation])
y_test = np.array([r["label"] for r in test])

print("\nTraining Logistic Regression...", flush=True)

classifier = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

classifier.fit(X_train, y_train)

validation_probabilities = classifier.predict_proba(
    X_validation
)[:, 1]

# Select threshold using validation data only.

thresholds = np.linspace(0.05, 0.95, 91)

threshold = float(max(
    thresholds,
    key=lambda t: f1_score(
        y_validation,
        validation_probabilities >= t,
        zero_division=0
    )
))

print(
    f"Selected validation threshold: {threshold:.2f}",
    flush=True
)

# Final evaluation on held-out test data.

probabilities = classifier.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

def metrics(y, pred, score):

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(
            average_precision_score(y, score)
        ),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist()
    }

results = metrics(
    y_test, predictions, probabilities
)

majority_baseline = metrics(
    y_test,
    np.zeros(len(y_test), dtype=int),
    np.zeros(len(y_test))
)

# Save the exact split for subsequent model comparisons.

split_data = {
    "train": [r["pair_id"] for r in train],
    "validation": [r["pair_id"] for r in validation],
    "test": [r["pair_id"] for r in test]
}

(DATA / "evaluation_split.json").write_text(
    json.dumps(split_data, indent=2),
    encoding="utf-8"
)

test_results = []

for row, probability, prediction in zip(
    test, probabilities, predictions
):

    test_results.append({
        "pair_id": row["pair_id"],
        "query_id": row["query_id"],
        "case_id": row["case_id"],
        "actual": row["label"],
        "predicted": int(prediction),
        "score": float(probability)
    })

(DATA / "ml_test_predictions.json").write_text(
    json.dumps(test_results, indent=2),
    encoding="utf-8"
)

joblib.dump(
    {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "threshold": threshold
    },
    DATA / "relevance_classifier.joblib"
)

report = {
    "milestone": "M13.4",
    "dataset": "Real Calcutta High Court judgment extracts",
    "label_source": "Provisional Gemini relevance labels",
    "human_verified_labels": 0,
    "model": "TF-IDF similarity + Logistic Regression",
    "class_weight": "balanced",
    "features": [
        "tfidf_cosine_similarity",
        "query_term_coverage",
        "log_shared_terms"
    ],
    "vocabulary_size": len(vectorizer.vocabulary_),
    "dataset_split": split_report,
    "classification_threshold": threshold,
    "threshold_selection": "Validation F1",
    "test_metrics": results,
    "majority_class_baseline": majority_baseline,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/m13_step4_ml_evaluation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== REAL DATASET ML EVALUATION ===")
print(json.dumps(report, indent=2))

print("\n=== CLASSIFICATION REPORT ===")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Not relevant", "Relevant"],
    zero_division=0
))

print("\n=== FINAL METRICS ===")

for name in [
    "accuracy", "precision", "recall",
    "f1", "roc_auc", "average_precision"
]:

    print(f"{name.upper():20s}: {results[name]*100:.2f}%")

print("\nM13.4 ML EVALUATION COMPLETED")
