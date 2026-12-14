from typing import Literal

from pydantic import BaseModel, Field, model_validator

ModCloxStrategy = Literal[
    "all",
    "format_char_lr",
    "pure_stylo_lr",
    "char_stylo_mean",
]


class CodeFile(BaseModel):
    path: str = Field(default="<input>", max_length=512)
    code: str = Field(max_length=200_000)


class CodePayload(BaseModel):
    code: str | None = Field(default=None, max_length=500_000)
    files: list[CodeFile] | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_payload(self) -> "CodePayload":
        if self.code is not None and self.files is not None:
            raise ValueError("Provide either code or files, not both.")
        if self.code is None and not self.files:
            raise ValueError("Provide code or a non-empty files list.")

        total_chars = len(self.code or "") + sum(
            len(file.code) for file in self.files or []
        )
        if total_chars > 1_000_000:
            raise ValueError("Combined source exceeds the 1,000,000 character limit.")
        return self
