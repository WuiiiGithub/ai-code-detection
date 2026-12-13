from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas import ModCloxStrategy


class ReviewSampleRequest(BaseModel):
    model: Literal["clox", "mod-clox"]
    code: str = Field(min_length=1, max_length=500_000)
    source_id: str = Field(min_length=1, max_length=160)
    group_id: str = Field(
        min_length=1,
        max_length=160,
        description="Repository/author/task group kept together during training splits.",
    )
    task_family: str = Field(default="unknown", max_length=120)
    threshold: float = Field(ge=0.0, le=1.0)
    strategy: ModCloxStrategy = "all"
    chunk_size_lines: int = Field(default=40, ge=12, le=240)
    overlap_lines: int = Field(default=8, ge=0, le=60)
    context_lines: int = Field(default=3, ge=0, le=12)

    @model_validator(mode="after")
    def validate_chunking(self) -> "ReviewSampleRequest":
        if self.overlap_lines >= self.chunk_size_lines:
            raise ValueError("overlap_lines must be smaller than chunk_size_lines.")
        if self.model == "clox" and self.strategy != "all":
            raise ValueError("strategy selection is only supported by mod-clox.")
        return self


class ReviewLabelRequest(BaseModel):
    target_label: Literal[
        "human_authored",
        "ai_generated",
        "mixed_or_assisted",
        "unknown",
    ]
    label_source: Literal[
        "verified_provenance",
        "author_attestation",
        "reviewer_inference",
        "teacher_pseudolabel",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    reviewer_id: str = Field(min_length=1, max_length=120)
    evidence_reference: str | None = Field(default=None, max_length=1000)
    note: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def require_provenance_reference(self) -> "ReviewLabelRequest":
        if self.label_source == "verified_provenance" and not (
            self.evidence_reference and self.evidence_reference.strip()
        ):
            raise ValueError(
                "verified_provenance labels require an evidence_reference."
            )
        return self
