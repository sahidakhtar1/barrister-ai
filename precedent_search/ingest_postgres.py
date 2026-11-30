import json
import hashlib
import getpass
from pathlib import Path
from collections import Counter

import psycopg
from psycopg.types.json import Jsonb
from openpyxl import load_workbook
from tqdm import tqdm

FILES = [
    Path.home() / "Downloads/in_calcutta_judgments_part1.xlsx",
    Path.home() / "Downloads/in_calcutta_judgments_part2.xlsx"
]

password = getpass.getpass("PostgreSQL password: ")

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname="barrister_precedent",
    user="postgres",
    password=password
)

stats = Counter()

def clean(value):
    if value is None:
        return None
    value = str(value).strip()
    return value or None

def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None

with conn.cursor() as cur:
    cur.execute("""
        CREATE TABLE IF NOT EXISTS judgments (
            case_id TEXT PRIMARY KEY,
            title TEXT,
            court TEXT NOT NULL,
            case_number TEXT,
            citation TEXT,
            decision_date TEXT,
            year INTEGER,
            judges TEXT,
            petitioner TEXT,
            respondent TEXT,
            disposition TEXT,
            source_url TEXT
        );

        CREATE TABLE IF NOT EXISTS judgment_chunks (
            chunk_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL
                REFERENCES judgments(case_id),
            chunk_index INTEGER,
            text TEXT NOT NULL,
            text_original TEXT,
            section_type TEXT,
            text_hash TEXT,
            source_file TEXT,
            raw_metadata JSONB
        );

        CREATE TABLE IF NOT EXISTS quarantined_chunks (
            chunk_id TEXT PRIMARY KEY,
            case_id TEXT,
            reason TEXT,
            source_file TEXT,
            raw_record JSONB
        );
    """)

conn.commit()

CASE_SQL = """
INSERT INTO judgments (
    case_id, title, court, case_number,
    citation, decision_date, year, judges,
    petitioner, respondent, disposition, source_url
)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
ON CONFLICT (case_id) DO UPDATE SET
    title = COALESCE(judgments.title, EXCLUDED.title),
    case_number = COALESCE(judgments.case_number, EXCLUDED.case_number),
    citation = COALESCE(judgments.citation, EXCLUDED.citation),
    decision_date = COALESCE(judgments.decision_date, EXCLUDED.decision_date),
    year = COALESCE(judgments.year, EXCLUDED.year),
    judges = COALESCE(judgments.judges, EXCLUDED.judges),
    petitioner = COALESCE(judgments.petitioner, EXCLUDED.petitioner),
    respondent = COALESCE(judgments.respondent, EXCLUDED.respondent),
    disposition = COALESCE(judgments.disposition, EXCLUDED.disposition),
    source_url = COALESCE(judgments.source_url, EXCLUDED.source_url)
"""

CHUNK_SQL = """
INSERT INTO judgment_chunks (
    chunk_id, case_id, chunk_index, text,
    text_original, section_type, text_hash,
    source_file, raw_metadata
)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
ON CONFLICT (chunk_id) DO NOTHING
"""

QUARANTINE_SQL = """
INSERT INTO quarantined_chunks (
    chunk_id, case_id, reason, source_file, raw_record
)
VALUES (%s,%s,%s,%s,%s)
ON CONFLICT (chunk_id) DO NOTHING
"""

cases = []
chunks = []
quarantine = []

def flush():
    with conn.cursor() as cur:
        if cases:
            cur.executemany(CASE_SQL, cases)
        if chunks:
            cur.executemany(CHUNK_SQL, chunks)
        if quarantine:
            cur.executemany(QUARANTINE_SQL, quarantine)

    conn.commit()

    cases.clear()
    chunks.clear()
    quarantine.clear()

for path in FILES:

    print(f"\nImporting {path.name}", flush=True)

    wb = load_workbook(
        path,
        read_only=True,
        data_only=True
    )

    rows = wb.active.iter_rows(values_only=True)
    headers = next(rows)

    for row in tqdm(rows, total=100000, unit="rows"):

        if not any(v is not None for v in row):
            continue

        stats["processed"] += 1

        raw = {
            str(key): value
            for key, value in zip(headers, row)
        }

        data = {
            key: clean(value)
            for key, value in raw.items()
        }

        case_id = data.get("case_id")
        chunk_id = data.get("chunk_id")
        court = data.get("court")
        text = data.get("text")

        raw_json = Jsonb(json.loads(
            json.dumps(raw, default=str)
        ))

        reason = None

        if not case_id or not chunk_id or not text:
            reason = "Missing mandatory field"
        elif not court:
            reason = "Missing court"
        elif court.casefold() not in (
            "calcutta high court",
            "high court of calcutta"
        ):
            reason = "Non-Calcutta court"

        if reason:
            quarantine.append((
                chunk_id or f"{path.stem}-{stats['processed']}",
                case_id,
                reason,
                path.name,
                raw_json
            ))

            stats["quarantined"] += 1
            stats[reason] += 1

        else:
            normalized_court = "Calcutta High Court"

            if court != normalized_court:
                stats["court_normalized"] += 1

            cases.append((
                case_id,
                data.get("title"),
                normalized_court,
                data.get("case_number"),
                data.get("citation"),
                data.get("decision_date"),
                safe_int(data.get("year")),
                data.get("judges"),
                data.get("petitioner"),
                data.get("respondent"),
                data.get("disposition"),
                data.get("source_url")
            ))

            original_text = str(raw["text"])

            digest = hashlib.sha256(
                " ".join(original_text.lower().split())
                .encode("utf-8")
            ).hexdigest()

            chunks.append((
                chunk_id,
                case_id,
                safe_int(data.get("chunk_index")),
                original_text,
                raw.get("text_original"),
                data.get("section_type"),
                digest,
                path.name,
                raw_json
            ))

            stats["accepted"] += 1

        if len(chunks) + len(quarantine) >= 500:
            flush()

    flush()
    wb.close()

print("\nCreating database indexes...")

with conn.cursor() as cur:
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_chunks_case
        ON judgment_chunks(case_id);

        CREATE INDEX IF NOT EXISTS idx_judgments_year
        ON judgments(year);

        CREATE INDEX IF NOT EXISTS idx_chunks_hash
        ON judgment_chunks(text_hash);

        CREATE INDEX IF NOT EXISTS idx_chunks_fts
        ON judgment_chunks
        USING GIN (to_tsvector('english', text));
    """)

    for table in [
        "judgments",
        "judgment_chunks",
        "quarantined_chunks"
    ]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        stats[f"database_{table}"] = cur.fetchone()[0]

    cur.execute("""
        SELECT COUNT(*)
        FROM judgment_chunks c
        LEFT JOIN judgments j ON c.case_id = j.case_id
        WHERE j.case_id IS NULL
    """)

    stats["orphan_chunks"] = cur.fetchone()[0]

conn.commit()
conn.close()

report = Path("reports/m7_database_ingestion.json")
report.parent.mkdir(parents=True, exist_ok=True)

report.write_text(
    json.dumps(dict(stats), indent=2),
    encoding="utf-8"
)

print("\n=== M7 DATABASE INGESTION REPORT ===")
print(json.dumps(dict(stats), indent=2))
print(f"\nReport saved: {report.resolve()}")
print("\nM7 DATABASE INGESTION COMPLETED")
