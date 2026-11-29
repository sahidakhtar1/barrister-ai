import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

domains = {

    "cheque_bounce": [
        "What are the essential ingredients of an offence under Section 138 of the Negotiable Instruments Act?",
        "When does the presumption of legally enforceable debt arise under Section 139?",
        "Can an accused rebut the presumption of liability in a cheque dishonour case?",
        "What is the limitation period for filing a cheque dishonour complaint?",
        "What happens when a statutory demand notice is not served?",
        "Can a security cheque attract liability under Section 138?",
        "When can directors be held liable for dishonour of a company cheque?",
        "What is the effect of settlement in cheque dishonour proceedings?",
        "When can criminal proceedings under Section 138 be quashed?",
        "How is compensation determined in cheque dishonour cases?"
    ],

    "consumer_dispute": [
        "What constitutes deficiency in service under consumer protection law?",
        "When can a consumer claim compensation for defective goods?",
        "How do courts determine medical negligence in consumer disputes?",
        "What remedies are available for unfair trade practices?",
        "Can a consumer claim compensation for delayed possession of a flat?",
        "What is the limitation period for filing a consumer complaint?",
        "When does a consumer forum have jurisdiction over insurance disputes?",
        "Can a commercial purchaser qualify as a consumer?",
        "How are compensation and damages determined in consumer disputes?",
        "When can consumer forum orders be challenged before the High Court?"
    ],

    "cyber_crime": [
        "What factors are considered when granting bail in online financial fraud cases?",
        "How do courts assess electronic evidence in criminal proceedings?",
        "What constitutes identity theft under information technology law?",
        "What remedies are available against unauthorized online banking transactions?",
        "When can criminal liability arise from online impersonation?",
        "How do courts consider allegations of phishing and digital payment fraud?",
        "What are the requirements for admissibility of electronic records?",
        "When can bank accounts be frozen during cybercrime investigations?",
        "How do courts assess criminal liability for unauthorized computer access?",
        "What factors justify anticipatory bail in cybercrime cases?"
    ],

    "motor_accident": [
        "How is compensation calculated in fatal motor accident claims?",
        "How is the multiplier determined in motor accident compensation?",
        "When is an insurance company liable to compensate accident victims?",
        "How is future loss of income calculated for permanent disability?",
        "What is the effect of contributory negligence on accident compensation?",
        "How is compensation determined when the deceased has no documented income?",
        "When can an insurer recover compensation from a vehicle owner?",
        "How do courts determine compensation for loss of consortium?",
        "What evidence establishes negligence in motor accident claims?",
        "When can a High Court enhance compensation awarded by a motor accident tribunal?"
    ],

    "criminal_law": [
        "What factors are considered by the Calcutta High Court when deciding criminal bail applications?",
        "When can a murder conviction be based on circumstantial evidence?",
        "What is the evidentiary value of a dying declaration?",
        "How do courts distinguish murder from culpable homicide not amounting to murder?",
        "When can a criminal conviction be based on a single eyewitness?",
        "How do courts evaluate recovery of weapons based on disclosure statements?",
        "What factors justify cancellation of bail in serious criminal cases?",
        "When can an accused claim the right of private defence?",
        "How do courts assess contradictions in witness testimony?",
        "When can a High Court overturn a murder conviction?"
    ]
}

queries = []

for domain, questions in domains.items():
    for question in questions:
        queries.append({
            "query_id": f"Q{len(queries)+1:03d}",
            "domain": domain,
            "query": question
        })

output = ROOT / "data/evaluation/evaluation_queries.json"

output.write_text(
    json.dumps(queries, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

report = {
    "milestone": "M13.1",
    "total_queries": len(queries),
    "total_domains": len(domains),
    "queries_per_domain": dict(
        Counter(q["domain"] for q in queries)
    ),
    "unique_queries": len(set(q["query"] for q in queries)),
    "target_candidate_pairs": len(queries) * 20,
    "query_origin": "Manually designed evaluation queries",
    "judgment_source": "Real Calcutta High Court dataset",
    "relevance_labels": "Pending"
}

(ROOT / "reports/m13_step1_queries.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

assert len(queries) == 50
assert report["unique_queries"] == 50

print(json.dumps(report, indent=2))
print("\nM13.1 EVALUATION QUERIES CREATED")
