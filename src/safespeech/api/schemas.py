"""HTTP schema models for SafeSpeech live API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModerateHindiRequest(BaseModel):
    """Input payload for Hindi moderation endpoint."""

    text: str = Field(..., description="Hindi text to moderate", min_length=1, max_length=2000)


class InfluentialWord(BaseModel):
    """Word-level attribution entry."""

    word: str
    influence: float


class ReplacementEntry(BaseModel):
    """Word replacement audit record."""

    from_: str = Field(..., alias="from")
    to: str


class MitigationPayload(BaseModel):
    """Mitigation metadata for hateful inputs."""

    iterations: int
    success: bool
    replacements: list[ReplacementEntry]


class ModerateHindiResponse(BaseModel):
    """Normalized response for live moderation."""

    input_text: str
    is_hate: bool
    classification_label: str
    classification_probability: float
    influential_words: list[InfluentialWord]
    output_text: str
    mitigation: MitigationPayload | None = None
