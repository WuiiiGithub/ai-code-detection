from typing import Literal

from pydantic import BaseModel, Field, model_validator

ModCloxStrategy = Literal[
    "all",
    "format_char_lr",
    "pure_stylo_lr",
    "char_stylo_mean",
    "lora_adapted",
]


class CodeFile(BaseModel):
    path: str = Field(default="<input>", max_length=512)
    code: str = Field(max_length=200_000)


class AnalyzeRequest(BaseModel):
    model: Literal["clox", "mod-clox"]
    threshold: float = Field(ge=0.0, le=1.0)
    strategy: ModCloxStrategy = "all"
    task_family: str = Field(default="unknown", max_length=120)
    code: str | None = Field(default=None, max_length=500_000)
    files: list[CodeFile] | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_payload(self) -> "AnalyzeRequest":
        if self.code is not None and self.files is not None:
            raise ValueError("Provide either code or files, not both.")
        if self.model == "mod-clox":
            if self.code is None or self.files is not None:
                raise ValueError("mod-clox requires one Python program in code.")
        else:
            if self.code is None and not self.files:
                raise ValueError("clox requires code or a non-empty files list.")
            if self.strategy != "all":
                raise ValueError("strategy selection is only supported by mod-clox.")

        total_chars = len(self.code or "") + sum(
            len(file.code) for file in self.files or []
        )
        if total_chars > 1_000_000:
            raise ValueError("Combined source exceeds the 1,000,000 character limit.")
        return self
