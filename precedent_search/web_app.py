import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Barrister AI - Precedent Search")

engine = None
lock = threading.Lock()


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)


def get_engine():
    global engine

    if engine is None:
        print("Loading AI models...", flush=True)

        from rag_engine import PrecedentRAG

        engine = PrecedentRAG(
            os.environ["PRECEDENT_DB_PASSWORD"],
            os.environ["GEMINI_API_KEY"],
            allow_cloud_processing=True
        )

        print("AI models ready", flush=True)

    return engine


@app.get("/", response_class=HTMLResponse)
def home():
    return Path(__file__).with_name(
        "precedent_ui.html"
    ).read_text(encoding="utf-8-sig")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": engine is not None
    }


@app.post("/api/precedent/search")
def search(request: SearchRequest):

    if not request.query.strip():
        raise HTTPException(400, "Query is required")

    try:
        with lock:
            return get_engine().ask(
                request.query.strip(),
                top_k=5
            )

    except Exception as exc:
        print("Search failed:", type(exc).__name__, flush=True)
        raise HTTPException(
            500,
            "Search failed. Check the local server console."
        )
