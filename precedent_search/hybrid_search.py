import json
import time
import getpass
import re
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row

import faiss
import torch

torch.set_num_threads(2)
faiss.omp_set_num_threads(2)

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

BASE = Path(__file__).resolve().parent.parent

INDEX_DIR = BASE / "data/precedent_index"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

class HybridPrecedentSearch:

    def __init__(self, password):

        self.password = password

        print("Loading FAISS HNSW index...", flush=True)

        self.index = faiss.read_index(
            str(INDEX_DIR / "precedent_hnsw.faiss")
        )

        self.index.hnsw.efSearch = 128

        self.metadata = json.loads(
            (INDEX_DIR / "metadata.json")
            .read_text(encoding="utf-8")
        )

        assert self.index.ntotal == len(self.metadata)

        print("Loading embedding model...", flush=True)

        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        print("Loading Cross-Encoder reranker...", flush=True)

        self.reranker = CrossEncoder(
            RERANKER_MODEL,
            device="cpu",
            max_length=512
        )

        print("Hybrid search engine ready", flush=True)

    def connect(self):

        return psycopg.connect(
            host="localhost",
            port=5432,
            dbname="barrister_precedent",
            user="postgres",
            password=self.password,
            row_factory=dict_row
        )

    def keyword_search(self, query, limit=50):

        stopwords = {
            "find", "show", "give", "cases",
            "case", "judgment", "judgments",
            "related", "regarding", "about",
            "precedent", "precedents",
            "the", "a", "an", "of", "for",
            "in", "on", "to", "and", "is",
            "with", "under", "me"
        }

        words = re.findall(
            r"[A-Za-z0-9]+",
            query.lower()
        )

        terms = list(dict.fromkeys(
            w for w in words
            if w not in stopwords
        ))[:20]

        if not terms:
            return []

        # OR search avoids requiring every word
        # in a natural-language query.
        search_query = " | ".join(terms)

        sql = """
            WITH q AS (
                SELECT to_tsquery(
                    'english', %s
                ) AS tsq
            )
            SELECT
                c.chunk_id,
                ts_rank_cd(
                    to_tsvector('english', c.text),
                    q.tsq
                ) AS keyword_score
            FROM judgment_chunks c
            CROSS JOIN q
            WHERE
                to_tsvector('english', c.text)
                @@ q.tsq
            ORDER BY keyword_score DESC,
                     c.chunk_id
            LIMIT %s
        """

        with self.connect() as conn:
            with conn.cursor() as cur:

                cur.execute(
                    sql,
                    (search_query, limit)
                )

                return cur.fetchall()

    def semantic_search(self, query, limit=50):

        vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32
        )

        scores, ids = self.index.search(
            vector,
            min(limit, self.index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], ids[0]):

            if idx < 0:
                continue

            results.append({
                "chunk_id": self.metadata[idx]["chunk_id"],
                "semantic_score": float(score)
            })

        return results

    def reciprocal_rank_fusion(
        self,
        keyword,
        semantic,
        k=60
    ):

        fused = {}

        for source, results in [
            ("keyword", keyword),
            ("semantic", semantic)
        ]:

            for rank, result in enumerate(results, 1):

                cid = result["chunk_id"]

                if cid not in fused:
                    fused[cid] = {
                        "chunk_id": cid,
                        "rrf_score": 0.0,
                        "sources": []
                    }

                fused[cid]["rrf_score"] += (
                    1.0 / (k + rank)
                )

                fused[cid]["sources"].append(source)

                fused[cid].update(result)

        return sorted(
            fused.values(),
            key=lambda x: (
                -x["rrf_score"],
                x["chunk_id"]
            )
        )

    def fetch_details(self, candidates):

        if not candidates:
            return []

        ids = [
            item["chunk_id"]
            for item in candidates
        ]

        sql = """
            SELECT
                c.chunk_id,
                c.case_id,
                c.text,
                c.section_type,
                j.title,
                j.court,
                j.year,
                j.case_number,
                j.citation,
                j.decision_date,
                j.source_url
            FROM judgment_chunks c
            JOIN judgments j
                ON c.case_id = j.case_id
            WHERE c.chunk_id = ANY(%s)
        """

        with self.connect() as conn:
            with conn.cursor() as cur:

                cur.execute(sql, (ids,))
                rows = cur.fetchall()

        mapping = {
            row["chunk_id"]: row
            for row in rows
        }

        return [
            {**item, **mapping[item["chunk_id"]]}
            for item in candidates
            if item["chunk_id"] in mapping
        ]

    def rerank(self, query, candidates):

        if not candidates:
            return []

        pairs = [
            (
                query,
                (item.get("title") or "")
                + "\n"
                + item["text"]
            )
            for item in candidates
        ]

        scores = np.asarray(
            self.reranker.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False
            )
        ).reshape(-1)

        for item, score in zip(candidates, scores):
            item["reranker_score"] = float(score)

        return sorted(
            candidates,
            key=lambda x: x["reranker_score"],
            reverse=True
        )

    def search(self, query, top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        start = time.perf_counter()

        print("Running keyword search...", flush=True)

        keyword = self.keyword_search(query)

        print("Running semantic search...", flush=True)

        semantic = self.semantic_search(query)

        print("Combining results using RRF...", flush=True)

        fused = self.reciprocal_rank_fusion(
            keyword,
            semantic
        )

        candidates = self.fetch_details(fused[:20])

        print("Reranking candidates...", flush=True)

        ranked = self.rerank(query, candidates)

        # Return distinct cases rather than
        # multiple chunks from the same judgment.

        seen = set()
        results = []

        for item in ranked:

            if item["case_id"] in seen:
                continue

            seen.add(item["case_id"])
            results.append(item)

            if len(results) >= top_k:
                break

        return {
            "query": query,
            "keyword_candidates": len(keyword),
            "semantic_candidates": len(semantic),
            "fused_candidates": len(fused),
            "reranked_candidates": len(candidates),
            "latency_ms": round(
                (time.perf_counter() - start) * 1000,
                2
            ),
            "results": results
        }


def main():

    print("=== M10 HYBRID PRECEDENT SEARCH ===")

    password = getpass.getpass(
        "PostgreSQL password: "
    )

    engine = HybridPrecedentSearch(password)

    queries = [
        "Cheque dishonour under Section 138 "
        "of Negotiable Instruments Act",

        "Compensation for motor accident "
        "caused by negligent driving",

        "Bail application in criminal proceedings"
    ]

    reports = []

    for query in queries:

        print("\n" + "=" * 60)
        print("QUERY:", query)

        response = engine.search(query)

        print(
            "Keyword candidates:",
            response["keyword_candidates"]
        )

        print(
            "Semantic candidates:",
            response["semantic_candidates"]
        )

        print(
            "Fused candidates:",
            response["fused_candidates"]
        )

        print(
            "Latency:",
            response["latency_ms"],
            "ms"
        )

        for rank, item in enumerate(
            response["results"], 1
        ):

            print("\nRank:", rank)
            print("Case ID:", item["case_id"])
            print("Title:", item["title"])
            print("Year:", item["year"])
            print("Sources:", item["sources"])
            print("RRF:", item["rrf_score"])
            print("Reranker:", item["reranker_score"])
            print("Extract:", item["text"][:300])

        reports.append({
            **response,
            "results": [
                {
                    k: v
                    for k, v in item.items()
                    if k != "text"
                }
                for item in response["results"]
            ]
        })

    checks = {
        "keyword_search_executed": all(
            r["keyword_candidates"] > 0
            for r in reports
        ),
        "semantic_search_executed": all(
            r["semantic_candidates"] > 0
            for r in reports
        ),
        "hybrid_fusion_executed": all(
            r["fused_candidates"] > 0
            for r in reports
        ),
        "reranking_executed": all(
            r["reranked_candidates"] > 0
            for r in reports
        ),
        "distinct_cases_returned": all(
            len(r["results"]) ==
            len({
                x["case_id"]
                for x in r["results"]
            })
            for r in reports
        )
    }

    report = {
        "technology": "PostgreSQL + FAISS HNSW",
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "fusion_algorithm": "RRF",
        "rrf_k": 60,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "tests": reports
    }

    report_dir = BASE / "reports"
    report_dir.mkdir(exist_ok=True)

    (report_dir / "m10_hybrid_search_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n=== M10 VALIDATION ===")

    for name, passed in checks.items():

        print(
            name,
            ": PASS" if passed else ": FAIL"
        )

    if all(checks.values()):
        print("\nM10 HYBRID SEARCH COMPLETED")
    else:
        print("\nM10 REQUIRES ATTENTION")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
