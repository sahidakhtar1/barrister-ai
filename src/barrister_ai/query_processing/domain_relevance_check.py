
import logging
import re
import pandas as pd
from pathlib import Path
from typing import Any

import joblib
import numpy as np


logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # barrister-ai/
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "domain_relevance.joblib"

class DomianRelevanceChecker:
    """Loads a pre-trained TF-IDF + Logistic Regression intent classifier.

    Parameters
    ----------
    model_path:
        Path to the ``*.joblib`` file produced by ``train_and_save_model.py``.
        Defaults to ``models/intent_classifier.joblib`` relative to the
        project root.
    probability_threshold:
        Override the threshold stored in the model file.  Pass ``None``
        (default) to use the value embedded at training time.
    fallback_intent:
        Override the fallback intent stored in the model file.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
    ) -> None:
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._load(path)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self, path: Path) -> None:
        """Load a persisted model from *path*."""
        print(f"Load model at {path}")
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found at '{path}'.  "
                "Run train_and_save_model.py to generate it first:\n"
                "  python scripts/pipelines/query_intent_pipeline/train_and_save_model.py"
            )
        data = joblib.load(path)
        self._pipeline = data["pipeline"]
        self._fitted = True
        logger.info("IntentClassifier loaded from %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "DomianRelevanceChecker":
        """Load a persisted classifier from an explicit *path*."""
        return cls(model_path=path)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def check_domain_relevance(self, query: str) -> str:
        """Classify *query* and return a structured intent result.

        Returns
        -------
        string
        """
        print(f"classify query = {query}")
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if not self._fitted:
            raise RuntimeError("Classifier is not fitted yet.")

        query_df = pd.DataFrame({
            "query": [query]
        })
        prediction = self._pipeline.predict(query_df)[0]

        return prediction