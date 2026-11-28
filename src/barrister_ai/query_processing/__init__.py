"""Intent classification and agent routing for Barrister_AI."""

from barrister_ai.query_processing.classifier import IntentClassifier, classify_intent
from barrister_ai.query_processing.router import IntentRouter, route_query

__all__ = [
    "IntentClassifier",
    "classify_intent",
    "IntentRouter",
    "route_query",
]
