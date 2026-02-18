"""Application service for Hindi moderation and mitigation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from safespeech import SafeSpeechPipeline
from safespeech.config import SafeSpeechConfig
from safespeech.utils import get_logger

logger = get_logger("service.moderation")


@dataclass
class ModerationServiceConfig:
    """Runtime constraints for moderation requests."""

    max_text_length: int = 2000


class RuntimeMetrics:
    """Thread-safe in-memory counters for live API observability."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._request_count = 0
        self._hate_count = 0
        self._mitigation_attempt_count = 0
        self._mitigation_success_count = 0
        self._latencies_ms: list[float] = []

    def record(
        self,
        *,
        latency_ms: float,
        is_hate: bool,
        mitigation_attempted: bool,
        mitigation_success: bool,
    ) -> None:
        with self._lock:
            self._request_count += 1
            if is_hate:
                self._hate_count += 1
            if mitigation_attempted:
                self._mitigation_attempt_count += 1
            if mitigation_success:
                self._mitigation_success_count += 1
            self._latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            latencies = sorted(self._latencies_ms)
            request_count = self._request_count
            hate_count = self._hate_count
            mitigation_attempt_count = self._mitigation_attempt_count
            mitigation_success_count = self._mitigation_success_count

        def _percentile(values: list[float], q: float) -> float:
            if not values:
                return 0.0
            idx = max(0, min(len(values) - 1, int(round(q * (len(values) - 1)))))
            return float(values[idx])

        hate_rate = (hate_count / request_count) if request_count else 0.0
        mitigation_success_rate = (
            mitigation_success_count / mitigation_attempt_count
            if mitigation_attempt_count
            else 0.0
        )

        return {
            "request_count": request_count,
            "hate_count": hate_count,
            "hate_rate": hate_rate,
            "mitigation_attempt_count": mitigation_attempt_count,
            "mitigation_success_count": mitigation_success_count,
            "mitigation_success_rate": mitigation_success_rate,
            "latency_p50_ms": _percentile(latencies, 0.50),
            "latency_p95_ms": _percentile(latencies, 0.95),
            "latency_max_ms": max(latencies) if latencies else 0.0,
        }


class ModerationService:
    """Thin orchestration service over SafeSpeechPipeline for API adapters."""

    def __init__(
        self,
        pipeline: SafeSpeechPipeline,
        config: ModerationServiceConfig | None = None,
    ):
        self.pipeline = pipeline
        self.config = config or ModerationServiceConfig()
        self.metrics = RuntimeMetrics()

    @classmethod
    def from_checkpoints(
        cls,
        classifier_path: str | Path,
        mlm_path: str | Path,
        device: str | None = None,
        safespeech_config: SafeSpeechConfig | None = None,
        config: ModerationServiceConfig | None = None,
    ) -> ModerationService:
        """Construct service from local checkpoint paths."""
        pipeline = SafeSpeechPipeline.from_pretrained(
            classifier_path=classifier_path,
            mlm_path=mlm_path,
            device=device,
            config=safespeech_config,
        )
        return cls(pipeline=pipeline, config=config)

    def moderate_hindi(self, text: str) -> dict[str, Any]:
        """Moderate one Hindi text and return a stable API payload."""
        started_at = perf_counter()
        normalized_text = (text or "").strip()
        if not normalized_text:
            raise ValueError("text must be non-empty")
        if len(normalized_text) > self.config.max_text_length:
            raise ValueError(f"text exceeds max length {self.config.max_text_length} characters")

        result = self.pipeline(normalized_text, return_explanation=True)

        influential_words: list[dict[str, Any]] = []
        if result.attribution:
            for word, score in zip(
                result.attribution.words,
                result.attribution.normalized_attributions,
            ):
                if score > 0:
                    influential_words.append(
                        {
                            "word": word,
                            "influence": float(score),
                        }
                    )
            influential_words.sort(key=lambda x: x["influence"], reverse=True)

        mitigation: dict[str, Any] | None = None
        if result.mitigation:
            mitigation = {
                "iterations": int(result.mitigation.iterations),
                "success": bool(result.mitigation.success),
                "replacements": [
                    {"from": str(src), "to": str(dst)}
                    for src, dst in result.mitigation.replacements
                ],
            }

        payload = {
            "input_text": result.input_text,
            "is_hate": bool(result.is_hate),
            "classification_label": result.classification_label,
            "classification_probability": float(result.classification_probability),
            "influential_words": influential_words,
            "output_text": result.output_text,
            "mitigation": mitigation,
        }

        latency_ms = (perf_counter() - started_at) * 1000.0
        mitigation_attempted = payload["mitigation"] is not None
        mitigation_success = bool(payload["mitigation"] and payload["mitigation"]["success"])
        self.metrics.record(
            latency_ms=latency_ms,
            is_hate=payload["is_hate"],
            mitigation_attempted=mitigation_attempted,
            mitigation_success=mitigation_success,
        )

        logger.info(
            "moderation_complete is_hate=%s label=%s words=%s latency_ms=%.2f",
            payload["is_hate"],
            payload["classification_label"],
            len(payload["influential_words"]),
            latency_ms,
        )
        return payload

    def get_runtime_metrics(self) -> dict[str, float | int]:
        """Return current runtime metrics for API diagnostics."""
        return self.metrics.snapshot()
