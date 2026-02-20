"""Unit tests for live moderation service."""

from __future__ import annotations

import pytest

from safespeech.models.explainer import AttributionResult
from safespeech.models.mitigator import MitigationResult
from safespeech.pipeline.safespeech import SafeSpeechResult
from safespeech.service import ModerationService


class FakePipeline:
    """Pipeline stub for deterministic service tests."""

    def __init__(self, result: SafeSpeechResult):
        self._result = result

    def __call__(self, text: str, return_explanation: bool = True) -> SafeSpeechResult:
        return self._result


@pytest.mark.unit
def test_moderation_service_non_hate_returns_unchanged_text() -> None:
    result = SafeSpeechResult(
        input_text="नमस्ते दुनिया",
        is_hate=False,
        classification_label="non-hate",
        classification_probability=0.03,
        attribution=None,
        mitigation=None,
        output_text="नमस्ते दुनिया",
    )
    service = ModerationService(pipeline=FakePipeline(result))

    payload = service.moderate_hindi("नमस्ते दुनिया")

    assert payload["is_hate"] is False
    assert payload["influential_words"] == []
    assert payload["mitigation"] is None
    assert payload["output_text"] == "नमस्ते दुनिया"


@pytest.mark.unit
def test_moderation_service_hate_includes_influential_words_and_mitigation() -> None:
    attribution = AttributionResult(
        text="सब रंडी नाच",
        tokens=["सब", "रंडी", "नाच"],
        words=["सब", "रंडी", "नाच"],
        token_attributions=[0.1, 0.8, 0.2],
        word_attributions=[0.1, 0.8, 0.2],
        normalized_attributions=[0.1, 0.8, 0.2],
        positive_indices=[1, 2],
        positive_words=["रंडी", "नाच"],
        positive_intensities=[0.8, 0.2],
        hate_intensity=1.2,
        predicted_label=1,
    )
    mitigation = MitigationResult(
        original_text="सब रंडी नाच",
        mitigated_text="सब [replaced] नाच",
        iterations=1,
        original_label="hate",
        final_label="non-hate",
        success=True,
        replacements=[("रंडी", "[replaced]")],
    )
    result = SafeSpeechResult(
        input_text="सब रंडी नाच",
        is_hate=True,
        classification_label="hate",
        classification_probability=0.91,
        attribution=attribution,
        mitigation=mitigation,
        output_text="सब [replaced] नाच",
    )

    service = ModerationService(pipeline=FakePipeline(result))
    payload = service.moderate_hindi("सब रंडी नाच")

    assert payload["is_hate"] is True
    assert payload["influential_words"][0]["word"] == "रंडी"
    assert payload["mitigation"]["success"] is True
    assert payload["output_text"] == "सब [replaced] नाच"


@pytest.mark.unit
def test_moderation_service_rejects_empty_or_overlong_input() -> None:
    result = SafeSpeechResult(
        input_text="x",
        is_hate=False,
        classification_label="non-hate",
        classification_probability=0.1,
        attribution=None,
        mitigation=None,
        output_text="x",
    )
    service = ModerationService(pipeline=FakePipeline(result))

    with pytest.raises(ValueError, match="non-empty"):
        service.moderate_hindi("   ")

    with pytest.raises(ValueError, match="max length"):
        service.moderate_hindi("x" * 2001)


@pytest.mark.unit
def test_moderation_service_tracks_runtime_metrics() -> None:
    result = SafeSpeechResult(
        input_text="नमस्ते",
        is_hate=False,
        classification_label="non-hate",
        classification_probability=0.2,
        attribution=None,
        mitigation=None,
        output_text="नमस्ते",
    )
    service = ModerationService(pipeline=FakePipeline(result))
    service.moderate_hindi("नमस्ते")
    snapshot = service.get_runtime_metrics()

    assert snapshot["request_count"] == 1
    assert snapshot["hate_count"] == 0
    assert snapshot["latency_p95_ms"] >= 0.0
