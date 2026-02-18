"""Unit tests for live FastAPI moderation endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from safespeech.api.app import create_app


class FakeModerationService:
    """Service stub for API contract tests."""

    def __init__(self) -> None:
        self._request_count = 0
        self._hate_count = 0
        self._mitigation_attempt_count = 0

    def moderate_hindi(self, text: str) -> dict:
        self._request_count += 1
        if not text.strip():
            raise ValueError("text must be non-empty")
        if "रंडी" in text:
            self._hate_count += 1
            self._mitigation_attempt_count += 1
            return {
                "input_text": text,
                "is_hate": True,
                "classification_label": "hate",
                "classification_probability": 0.88,
                "influential_words": [{"word": "रंडी", "influence": 0.91}],
                "output_text": text.replace("रंडी", "महिला"),
                "mitigation": {
                    "iterations": 1,
                    "success": True,
                    "replacements": [{"from": "रंडी", "to": "महिला"}],
                },
            }
        return {
            "input_text": text,
            "is_hate": False,
            "classification_label": "non-hate",
            "classification_probability": 0.07,
            "influential_words": [],
            "output_text": text,
            "mitigation": None,
        }

    def get_runtime_metrics(self) -> dict:
        return {
            "request_count": self._request_count,
            "hate_count": self._hate_count,
            "hate_rate": (self._hate_count / self._request_count) if self._request_count else 0.0,
            "mitigation_attempt_count": self._mitigation_attempt_count,
            "mitigation_success_count": self._mitigation_attempt_count,
            "mitigation_success_rate": 1.0 if self._mitigation_attempt_count else 0.0,
            "latency_p50_ms": 0.1,
            "latency_p95_ms": 0.2,
            "latency_max_ms": 0.2,
        }


@pytest.mark.unit
def test_health_endpoint() -> None:
    app = create_app(service=FakeModerationService())
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.unit
def test_non_hate_request_returns_no_mitigation() -> None:
    app = create_app(service=FakeModerationService())
    with TestClient(app) as client:
        response = client.post("/v1/moderate-hindi", json={"text": "नमस्ते दुनिया"})

    assert response.status_code == 200
    body = response.json()
    assert body["is_hate"] is False
    assert body["mitigation"] is None
    assert body["output_text"] == "नमस्ते दुनिया"


@pytest.mark.unit
def test_hate_request_returns_influential_words_and_rewrite() -> None:
    app = create_app(service=FakeModerationService())
    with TestClient(app) as client:
        response = client.post("/v1/moderate-hindi", json={"text": "सब रंडी नाच"})

    assert response.status_code == 200
    body = response.json()
    assert body["is_hate"] is True
    assert body["influential_words"][0]["word"] == "रंडी"
    assert body["mitigation"]["success"] is True


@pytest.mark.unit
def test_empty_text_returns_validation_error() -> None:
    app = create_app(service=FakeModerationService())
    with TestClient(app) as client:
        response = client.post("/v1/moderate-hindi", json={"text": "   "})

    assert response.status_code == 422


@pytest.mark.unit
def test_metrics_endpoint_reports_runtime_counts() -> None:
    app = create_app(service=FakeModerationService())
    with TestClient(app) as client:
        client.post("/v1/moderate-hindi", json={"text": "नमस्ते"})
        client.post("/v1/moderate-hindi", json={"text": "सब रंडी नाच"})
        response = client.get("/metrics")

    assert response.status_code == 200
    body = response.json()
    assert body["request_count"] == 2
    assert body["hate_count"] == 1
    assert body["mitigation_attempt_count"] == 1
