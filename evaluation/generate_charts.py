import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/evaluation"
REPORTS = ROOT / "reports"
OUT = REPORTS / "evaluation_charts"

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUT / name,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Created: {name}", flush=True)

models = {
    "Traditional ML":
        "ml_test_predictions.json",
    "Semantic":
        "semantic_test_predictions.json",
    "Hybrid":
        "hybrid_test_predictions.json",
    "Cross-Encoder":
        "cross_encoder_test_predictions.json",
    "Hybrid + CE":
        "reranked_test_predictions.json"
}

predictions = {
    name: load(DATA / filename)
    for name, filename in models.items()
}

ml = load(
    REPORTS / "m13_step4_ml_evaluation.json"
)

semantic = load(
    REPORTS / "m13_step5_semantic_evaluation.json"
)

hybrid = load(
    REPORTS / "m13_step6_hybrid_evaluation.json"
)

reranker = load(
    REPORTS / "m13_step7_reranker_evaluation.json"
)

rag = load(
    REPORTS / "m13_step8_rag_evaluation.json"
)

metrics = {
    "Traditional ML": ml["test_metrics"],
    "Semantic": semantic["test_metrics"],
    "Hybrid": hybrid["test_metrics"],
    "Cross-Encoder":
        reranker["standalone_cross_encoder"]["test_metrics"],
    "Hybrid + CE":
        reranker["hybrid_cross_encoder"]["test_metrics"]
}

# Chart 1: Model comparison

fig, ax = plt.subplots(figsize=(13, 7))

names = list(metrics)

metric_names = [
    "accuracy", "precision", "recall", "f1"
]

x = np.arange(len(names))
width = 0.19

for i, metric in enumerate(metric_names):

    values = [
        metrics[name][metric] * 100
        for name in names
    ]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=metric.upper()
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=2
    )

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0, 110)
ax.set_ylabel("Score (%)")
ax.set_title(
    "Barrister AI - Comparative Model Performance",
    fontweight="bold"
)
ax.legend(loc="upper center", ncol=4)
ax.grid(axis="y", alpha=0.2)

save(fig, "01_model_comparison.png")

# Chart 2: ROC curves

fig, ax = plt.subplots(figsize=(9, 7))

for name, rows in predictions.items():

    y = [r["actual"] for r in rows]
    scores = [r["score"] for r in rows]

    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)

    ax.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name} (AUC={auc:.3f})"
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random baseline"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(
    "ROC Curve - Real Judgment Evaluation",
    fontweight="bold"
)
ax.legend(loc="lower right")
ax.grid(alpha=0.2)

save(fig, "02_roc_curves.png")

# Chart 3: Precision-recall curves

fig, ax = plt.subplots(figsize=(9, 7))

for name, rows in predictions.items():

    y = [r["actual"] for r in rows]
    scores = [r["score"] for r in rows]

    precision, recall, _ = precision_recall_curve(
        y, scores
    )

    ap = average_precision_score(y, scores)

    ax.plot(
        recall, precision,
        linewidth=2,
        label=f"{name} (AP={ap:.3f})"
    )

baseline = np.mean([
    r["actual"]
    for r in predictions["Traditional ML"]
])

ax.axhline(
    baseline,
    linestyle="--",
    color="gray",
    label=f"Positive prevalence ({baseline:.2f})"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(
    "Precision-Recall Curve",
    fontweight="bold"
)
ax.legend()
ax.grid(alpha=0.2)

save(fig, "03_precision_recall_curves.png")

# Chart 4: Individual confusion matrices

for i, (name, rows) in enumerate(
    predictions.items(), 1
):

    cm = confusion_matrix(
        [r["actual"] for r in rows],
        [r["predicted"] for r in rows],
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.imshow(
        cm,
        cmap="Blues",
        vmin=0,
        vmax=200
    )

    for row in range(2):
        for col in range(2):

            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=26,
                fontweight="bold",
                color=(
                    "white"
                    if cm[row, col] > 100
                    else "black"
                )
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Not relevant", "Relevant"
    ])

    ax.set_yticklabels([
        "Not relevant", "Relevant"
    ])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(
        f"Confusion Matrix - {name}",
        fontweight="bold"
    )

    save(fig, f"04_{i}_confusion_matrix.png")

# Chart 5: RAG evaluation

rag_metrics = {
    "Faithfulness": rag["faithfulness"],
    "Answer relevance": rag["answer_relevance"],
    "Context precision@5":
        rag["context_precision_at_5"],
    "Context recall@5":
        rag["context_recall_at_5"],
    "Source reference validity":
        rag["source_reference_validity"],
    "Abstention appropriateness":
        rag["abstention_appropriateness"]
}

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    list(rag_metrics),
    [v * 100 for v in rag_metrics.values()]
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4
)

ax.set_xlim(0, 115)
ax.set_xlabel("Score (%)")
ax.set_title(
    "RAG Evaluation - 10 Held-Out Queries",
    fontweight="bold"
)

ax.invert_yaxis()
ax.grid(axis="x", alpha=0.2)

save(fig, "05_rag_evaluation.png")

# Chart 6: Dataset distribution

labels = load(DATA / "labelled_pairs.json")

relevant = sum(
    r["relevance_label"] == 1
    for r in labels
)

irrelevant = sum(
    r["relevance_label"] == 0
    for r in labels
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.pie(
    [relevant, irrelevant],
    labels=["Relevant", "Not relevant"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.4}
)

ax.text(
    0, 0,
    f"{relevant + irrelevant:,}\nPairs",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold"
)

ax.set_title(
    "Real Judgment Relevance Distribution",
    fontweight="bold"
)

save(fig, "06_dataset_distribution.png")

# Chart 7: RAG domain performance

from collections import defaultdict

pairs = {
    p["pair_id"]: p
    for p in load(DATA / "candidate_pairs.json")
}

rag_rows = load(
    DATA / "rag_evaluation_results.json"
)

domains = defaultdict(list)

for row in rag_rows:

    pid = row["selected_pairs"][0]
    domain = pairs[pid]["domain"]

    domains[domain].append(row)

names = list(domains)

context = [
    np.mean([
        r["context_precision_at_5"]
        for r in domains[d]
    ]) * 100
    for d in names
]

relevance = [
    np.mean([
        r["assessment"]["answer_relevance"]
        for r in domains[d]
    ]) * 100
    for d in names
]

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(names))

ax.bar(
    x - 0.18,
    context,
    0.36,
    label="Context precision"
)

ax.bar(
    x + 0.18,
    relevance,
    0.36,
    label="Answer relevance"
)

ax.set_xticks(x)
ax.set_xticklabels([
    d.replace("_", " ").title()
    for d in names
])

ax.set_ylim(0, 110)
ax.set_ylabel("Score (%)")
ax.set_title(
    "RAG Performance by Legal Domain",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save(fig, "07_domain_performance.png")

# Chart 8: ANN performance

ann = load(REPORTS / "m9_faiss_report.json")

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["HNSW ANN", "Exact Search"],
    [
        ann["ann_mean_ms_per_query"],
        ann["exact_mean_ms_per_query"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.3f ms",
    padding=4
)

ax.set_ylabel("Mean index search latency (ms)")

ax.set_title(
    "FAISS ANN vs Exact Vector Search",
    fontweight="bold"
)

ax.set_ylim(
    0,
    ann["exact_mean_ms_per_query"] * 1.25
)

save(fig, "08_ann_performance.png")

files = sorted(
    p.name for p in OUT.glob("*.png")
)

report = {
    "milestone": "M13.9",
    "charts_generated": len(files),
    "output_directory": str(OUT),
    "charts": files,
    "label_source": "Provisional Gemini labels",
    "human_verified": False
}

(REPORTS / "m13_step9_visualizations.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== VISUALIZATION REPORT ===")
print(json.dumps(report, indent=2))

print("\nM13.9 VISUALIZATION COMPLETED")
