import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

def load(filename):
    return json.loads(
        (REPORTS / filename).read_text(
            encoding="utf-8-sig"
        )
    )

print("Consolidating capstone results...", flush=True)

audit = load("m6_data_validation.json")
db = load("m7_database_ingestion.json")
embeddings = load("m8_embeddings_report.json")
ann = load("m9_faiss_report.json")
retrieval = load("m10_hybrid_search_report.json")

queries = load("m13_step1_queries.json")
candidates = load("m13_step2_candidates.json")
labels = load("m13_step3_labels.json")

ml = load("m13_step4_ml_evaluation.json")
semantic = load("m13_step5_semantic_evaluation.json")
hybrid = load("m13_step6_hybrid_evaluation.json")
reranker = load("m13_step7_reranker_evaluation.json")
rag = load("m13_step8_rag_evaluation.json")
charts = load("m13_step9_visualizations.json")

models = {
    "Traditional ML": ml["test_metrics"],
    "Semantic Transformer": semantic["test_metrics"],
    "Hybrid": hybrid["test_metrics"],
    "Cross-Encoder":
        reranker["standalone_cross_encoder"]["test_metrics"],
    "Hybrid + Cross-Encoder":
        reranker["hybrid_cross_encoder"]["test_metrics"]
}

assert labels["assessed_pairs"] == 1000
assert rag["complete"]
assert rag["evaluated_queries"] == 10
assert charts["charts_generated"] == 12

for filename in charts["charts"]:
    path = REPORTS / "evaluation_charts" / filename
    assert path.exists() and path.stat().st_size > 0

for name, metrics in models.items():
    assert sum(
        sum(row)
        for row in metrics["confusion_matrix"]
    ) == 200

def pct(value):
    return (
        f"{value * 100:.2f}%"
        if value is not None else "N/A"
    )

lines = []

def add(text=""):
    lines.append(text)

add("# Barrister AI")
add("## Intelligent Legal Precedent Search")
add("### IIT Kanpur Capstone - Technical Evaluation")
add()
add(f"Generated: {datetime.now():%Y-%m-%d %H:%M}")
add()

add("## 1. Executive Summary")
add()
add(
    "Barrister AI is an AI-assisted legal research "
    "prototype that retrieves relevant judgment "
    "extracts and generates evidence-linked answers "
    "to natural-language legal questions."
)
add()
add(
    "The prototype combines PostgreSQL, machine "
    "learning, transformer embeddings, approximate "
    "nearest neighbor search, hybrid retrieval, "
    "cross-encoder reranking and RAG."
)
add()

add("## 2. Problem Statement")
add()
add(
    "Legal precedent discovery requires researchers "
    "to search large volumes of judgments, identify "
    "relevant legal reasoning and verify supporting "
    "evidence. Keyword-only search may miss semantic "
    "relationships, while standalone LLMs may "
    "generate unsupported legal claims."
)
add()
add(
    "Our objective is to combine structured legal "
    "data, lexical and semantic retrieval, and "
    "evidence-grounded generation in a single "
    "research interface."
)
add()

add("## 3. Dataset and Database")
add()
add("| Parameter | Value |")
add("|---|---:|")

dataset_stats = {
    "Original judgment chunks": 200000,
    "Original unique case IDs": 127068,
    "Accepted Calcutta High Court chunks":
        db["database_judgment_chunks"],
    "Accepted case IDs":
        db["database_judgments"],
    "Quarantined chunks":
        db["database_quarantined_chunks"],
    "Orphan chunks": db["orphan_chunks"],
    "Indexed semantic vectors":
        ann["vector_count"],
    "Embedding dimensions":
        ann["dimensions"]
}

for key, value in dataset_stats.items():
    add(f"| {key} | {value:,} |")

add()
add(
    "PostgreSQL stores judgment metadata, text "
    "chunks and quarantined records. GIN indexes "
    "support full-text search."
)
add()
add(
    "Semantic indexing covers 10,000 selected "
    "chunks. Keyword search covers the accepted "
    "197,354 chunks."
)
add()

add("## 4. Architecture")
add()
add("```mermaid")
add("flowchart TD")
add("    A[Legal Query] --> B[FastAPI]")
add("    B --> C[PostgreSQL Full Text Search]")
add("    B --> D[MiniLM Embeddings]")
add("    D --> E[FAISS HNSW ANN]")
add("    C --> F[Reciprocal Rank Fusion]")
add("    E --> F")
add("    F --> G[Cross Encoder Reranking]")
add("    G --> H[RAG Evidence Construction]")
add("    H --> I[Gemini LLM]")
add("    I --> J[Source Reference Validation]")
add("    J --> K[Web Interface]")
add("```")
add()

add("## 5. Technology Selection Rationale")
add()
add("| Technology | Why selected |")
add("|---|---|")

technologies = [
    (
        "PostgreSQL",
        "Structured metadata, integrity and full-text search"
    ),
    (
        "TF-IDF",
        "Interpretable lexical relevance baseline"
    ),
    (
        "Logistic Regression",
        "Efficient supervised classification baseline"
    ),
    (
        "MiniLM Transformer",
        "Semantic understanding with low CPU requirements"
    ),
    (
        "FAISS",
        "Lightweight local vector indexing without Docker"
    ),
    (
        "HNSW",
        "Efficient approximate nearest neighbor retrieval"
    ),
    (
        "Hybrid Retrieval",
        "Complementary lexical and semantic matching"
    ),
    (
        "Reciprocal Rank Fusion",
        "Combine retrieval rankings without comparable raw scores"
    ),
    (
        "Cross-Encoder",
        "Joint query-document contextual scoring"
    ),
    (
        "RAG",
        "Supply retrieved legal evidence to the LLM"
    ),
    (
        "Gemini",
        "Accessible hosted LLM for prototype generation"
    ),
    (
        "FastAPI",
        "Lightweight REST API and local demonstration"
    ),
    (
        "HTML and JavaScript",
        "Standalone browser-based research interface"
    )
]

for technology, reason in technologies:
    add(f"| {technology} | {reason} |")

add()

add("## 6. Implemented Product Functionalities")
add()

functionalities = [
    "Natural-language legal query submission",
    "Real judgment dataset validation and ingestion",
    "PostgreSQL full-text retrieval",
    "Transformer-based semantic retrieval",
    "HNSW approximate nearest neighbor search",
    "Hybrid retrieval and reciprocal rank fusion",
    "Cross-encoder reranking",
    "Case-level deduplication",
    "Evidence-grounded legal answer generation",
    "Relevant judgment and source extract display",
    "Source-reference validation",
    "Insufficient-evidence handling",
    "Response latency and token usage tracking",
    "Offline comparative AI/ML evaluation",
    "Interactive standalone web application"
]

for item in functionalities:
    add(f"- {item}")

add()

add("## 7. ANN Performance")
add()
add("| Metric | Result |")
add("|---|---:|")
add(f"| Indexed vectors | {ann['vector_count']:,} |")
add(f"| Dimensions | {ann['dimensions']} |")
add(f"| ANN Recall@10 | {pct(ann['ann_recall_at_10'])} |")

add(
    f"| ANN mean index latency | "
    f"{ann['ann_mean_ms_per_query']:.4f} ms |"
)

add(
    f"| Exact mean index latency | "
    f"{ann['exact_mean_ms_per_query']:.4f} ms |"
)

speedup = (
    ann["exact_mean_ms_per_query"]
    / ann["ann_mean_ms_per_query"]
)

add(f"| Index search speedup | {speedup:.2f}x |")
add()
add(
    "ANN recall measures agreement with exact "
    "vector search, not legal relevance. The "
    "benchmark used stored-vector queries."
)
add()
add("![ANN performance](evaluation_charts/08_ann_performance.png)")
add()

add("## 8. Evaluation Dataset")
add()
add("| Parameter | Value |")
add("|---|---:|")
add("| Evaluation queries | 50 |")
add("| Legal domains | 5 |")
add(f"| Query-judgment pairs | {labels['total_pairs']} |")
add(f"| Relevant pairs | {labels['relevant']} |")
add(f"| Irrelevant pairs | {labels['not_relevant']} |")
add("| Human-verified labels | 0 |")
add("| Held-out test pairs | 200 |")
add("| Relevant test pairs | 18 |")
add("| Majority-class test baseline | 91% |")
add()
add(
    "Relevance labels were generated by Gemini. "
    "Training, validation and test partitions "
    "separate query IDs and case IDs. Thresholds "
    "and fusion weights were selected on validation "
    "data."
)
add()
add("![Dataset distribution](evaluation_charts/06_dataset_distribution.png)")
add()

add("## 9. Comparative AI/ML Evaluation")
add()

add(
    "| Model | Accuracy | Precision | Recall | "
    "F1 | ROC-AUC | Average Precision |"
)

add("|---|---:|---:|---:|---:|---:|---:|")

for name, metrics in models.items():

    values = [
        pct(metrics[k])
        for k in [
            "accuracy", "precision", "recall",
            "f1", "roc_auc", "average_precision"
        ]
    ]

    add(
        "| " + name + " | "
        + " | ".join(values) + " |"
    )

add()
add("### Key Experimental Findings")
add()

for metric in [
    "accuracy", "precision", "recall",
    "f1", "roc_auc", "average_precision"
]:

    best = max(
        m[metric] for m in models.values()
    )

    winners = [
        name for name, m in models.items()
        if abs(m[metric] - best) < 1e-9
    ]

    add(
        f"- Highest {metric}: "
        f"{', '.join(winners)} ({pct(best)})"
    )

add()
add(
    "Hybrid scoring recovered 14 of 18 relevant "
    "test pairs, compared with 9 for traditional ML. "
    "However, it produced more false positives."
)
add()
add(
    "Cross-encoder fusion improved average precision "
    "over hybrid scoring but did not improve test "
    "recall or F1."
)
add()
add(
    "These experiments compare scores on a fixed "
    "candidate pool. They do not establish the "
    "end-to-end retrieval performance of the "
    "deployed RRF pipeline."
)
add()
add("![Model comparison](evaluation_charts/01_model_comparison.png)")
add()
add("![ROC curves](evaluation_charts/02_roc_curves.png)")
add()
add("![Precision recall](evaluation_charts/03_precision_recall_curves.png)")
add()

add("## 10. RAG Evaluation")
add()
add("| Metric | Result |")
add("|---|---:|")

rag_fields = {
    "Faithfulness": "faithfulness",
    "Answer relevance": "answer_relevance",
    "Context precision@5": "context_precision_at_5",
    "Context recall@5": "context_recall_at_5",
    "Source reference validity": "source_reference_validity",
    "Abstention appropriateness": "abstention_appropriateness"
}

for name, field in rag_fields.items():
    add(f"| {name} | {pct(rag[field])} |")

add(
    f"| Evaluated queries | "
    f"{rag['evaluated_queries']} |"
)

add(
    f"| Mean generation latency | "
    f"{rag['average_generation_latency_ms']/1000:.2f} s |"
)

add(
    f"| Generation tokens | "
    f"{rag['total_generation_tokens']:,} |"
)

add()
add(
    "Faithfulness was averaged across six scorable "
    "responses. Four null scores were excluded."
)
add()
add(
    "Gemini acted as both generator and evaluator. "
    "Results are provisional and potentially biased. "
    "Context recall is measured only within the "
    "labelled candidate pool."
)
add()
add(
    "Source-reference validity confirms that "
    "referenced IDs exist in the supplied context; "
    "it does not establish factual correctness."
)
add()
add("![RAG evaluation](evaluation_charts/05_rag_evaluation.png)")
add()
add("![Domain performance](evaluation_charts/07_domain_performance.png)")
add()

add("## 11. Limitations")
add()

limitations = [
    "AI-generated relevance labels lack independent human verification.",
    "Only 18 positive examples exist in the held-out test set.",
    "The dataset is heavily imbalanced.",
    "Semantic indexing covers only 10,000 selected chunks.",
    "General-purpose transformers are not fine-tuned for Indian law.",
    "Model token limits can truncate legal reasoning.",
    "Citation and source URL fields are missing in the supplied dataset.",
    "Original judgment provenance and legal authority require verification.",
    "Offline retrieval experiments do not measure full-corpus recall.",
    "Gemini evaluates its own generated answers.",
    "Live retrieval latency requires optimization.",
    "The standalone UI is not integrated with other team modules.",
    "The prototype is not a substitute for professional legal advice."
]

for item in limitations:
    add(f"- {item}")

add()

add("## 12. Future Enhancements")
add()

enhancements = [
    "Independent legal expert relevance annotation",
    "Legal-BERT or legal-domain embedding fine-tuning",
    "Full-corpus semantic indexing",
    "Full-corpus retrieval evaluation",
    "Improved citation and judgment provenance",
    "Search latency optimization",
    "Independent RAG evaluation",
    "Integration with citation and summarisation modules",
    "Production security and deployment"
]

for item in enhancements:
    add(f"- {item}")

add()

add("## 13. Conclusion")
add()
add(
    "Barrister AI demonstrates a functional "
    "AI-assisted precedent research prototype "
    "using real judgment extracts, relational "
    "storage, ANN, machine learning, transformers, "
    "hybrid retrieval and RAG."
)
add()
add(
    "Experimental findings demonstrate complementary "
    "precision-recall trade-offs across model "
    "configurations. Retrieval quality, independent "
    "validation and response grounding remain "
    "important areas for improvement."
)
add()

add("## Appendix - Evaluation Visualizations")
add()

for filename in charts["charts"]:
    add(f"![{filename}](evaluation_charts/{filename})")
    add()

report_path = REPORTS / "BARRISTER_AI_CAPSTONE_REPORT.md"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

summary = {
    "milestone": "M13.10",
    "project": "Barrister AI - Precedent Search",
    "status": "Planned technical prototype completed",
    "dataset": dataset_stats,
    "ann_recall_at_10": ann["ann_recall_at_10"],
    "ann_speedup": speedup,
    "evaluation_pairs": labels["total_pairs"],
    "test_pairs": 200,
    "model_metrics": models,
    "rag_metrics": rag,
    "charts_generated": charts["charts_generated"],
    "human_validation_completed": False,
    "team_integration_completed": False,
    "production_ready": False,
    "report": str(report_path),
    "limitations": limitations
}

summary_path = REPORTS / "m13_step10_consolidated_report.json"

summary_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== FINAL CAPSTONE SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\nTechnical report:", report_path)
print("JSON summary:", summary_path)
print("\nM13.10 CONSOLIDATED REPORT COMPLETED")
print("PLANNED TECHNICAL CAPSTONE SCOPE COMPLETED")
