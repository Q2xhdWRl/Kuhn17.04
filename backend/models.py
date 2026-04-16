"""Pydantic data models for the Spendenbescheinigung validation pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OCRWord(BaseModel):
    text: str
    bbox: dict  # {"x", "y", "width", "height"}
    polygon: list[list[int]]
    confidence: float
    word_score: float = 0.0


class ExtractedField(BaseModel):
    field_key: str
    label: str
    value: str | None = None
    confidence: float = 0.0
    status: str = "missing"  # "found" | "missing" | "uncertain"
    source_words: list[OCRWord] = Field(default_factory=list)


class FormClassification(BaseModel):
    anlage_number: int  # 1-12
    zuwendung_type: str  # "Geldzuwendung" | "Sachzuwendung"
    entity_type: str  # description of issuer type
    title: str  # full form title
    confidence: float = 0.0
    matching_keywords: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    classification: FormClassification
    fields: list[ExtractedField]
    completeness_score: float  # 0.0-1.0
    mandatory_found: int
    mandatory_total: int
    status: str  # "green" | "yellow" | "red"
    warnings: list[str] = Field(default_factory=list)
