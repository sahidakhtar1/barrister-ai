import json
import hashlib
from pathlib import Path
from collections import Counter
from openpyxl import load_workbook
from tqdm import tqdm

files = [
    Path.home() / "Downloads/in_calcutta_judgments_part1.xlsx",
    Path.home() / "Downloads/in_calcutta_judgments_part2.xlsx"
]

fields = [
    "case_id", "chunk_id", "text", "court",
    "citation", "decision_date", "source_url",
    "year", "disposition"
]

report = {}
all_cases = set()
all_chunks = set()
all_hashes = set()

case_sets = []
chunk_sets = []

total_rows = 0
duplicate_chunks = 0
duplicate_texts = 0

for path in files:
    print(f"\nProcessing: {path.name}", flush=True)

    if not path.exists():
        raise FileNotFoundError(path)

    wb = load_workbook(path, read_only=True, data_only=True)
    rows = wb.active.iter_rows(values_only=True)
    headers = next(rows)
    idx = {name: i for i, name in enumerate(headers)}

    if not set(fields).issubset(idx):
        raise ValueError("Required columns missing")

    cases = set()
    chunks = set()
    hashes = set()
    missing = Counter()
    courts = Counter()
    years = Counter()

    count = 0
    local_dup_chunks = 0
    local_dup_texts = 0
    short_texts = 0

    for row in tqdm(rows, unit="rows", mininterval=2):

        if not any(v is not None for v in row):
            continue

        count += 1
        total_rows += 1

        values = {}

        for field in fields:
            value = row[idx[field]] if idx[field] < len(row) else None
            values[field] = "" if value is None else str(value).strip()

            if not values[field]:
                missing[field] += 1

        case_id = values["case_id"]
        chunk_id = values["chunk_id"]
        text = values["text"]

        if case_id:
            cases.add(case_id)
            all_cases.add(case_id)

        if chunk_id:
            if chunk_id in chunks:
                local_dup_chunks += 1

            if chunk_id in all_chunks:
                duplicate_chunks += 1

            chunks.add(chunk_id)
            all_chunks.add(chunk_id)

        if text:
            normalized = " ".join(text.lower().split())
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

            if digest in hashes:
                local_dup_texts += 1

            if digest in all_hashes:
                duplicate_texts += 1

            hashes.add(digest)
            all_hashes.add(digest)

            if len(text) < 100:
                short_texts += 1

        if values["court"]:
            courts[values["court"]] += 1

        if values["year"]:
            years[values["year"]] += 1

    wb.close()

    case_sets.append(cases)
    chunk_sets.append(chunks)

    report[path.name] = {
        "rows": count,
        "columns": len(headers),
        "unique_cases": len(cases),
        "unique_chunks": len(chunks),
        "duplicate_chunk_rows": local_dup_chunks,
        "duplicate_text_rows": local_dup_texts,
        "short_texts": short_texts,
        "missing_fields": {f: missing[f] for f in fields},
        "court_distribution": dict(courts),
        "year_distribution": dict(sorted(years.items()))
    }

    print(json.dumps(report[path.name], indent=2))

report["combined"] = {
    "total_rows": total_rows,
    "unique_cases": len(all_cases),
    "unique_chunks": len(all_chunks),
    "overlapping_case_ids": len(case_sets[0] & case_sets[1]),
    "overlapping_chunk_ids": len(chunk_sets[0] & chunk_sets[1]),
    "duplicate_chunk_rows": duplicate_chunks,
    "duplicate_text_rows": duplicate_texts
}

output = Path("reports/m6_data_validation.json")
output.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== COMBINED DATASET AUDIT ===")
print(json.dumps(report["combined"], indent=2))
print(f"\nReport saved: {output.resolve()}")
print("\nM6 DATA VALIDATION COMPLETED")
