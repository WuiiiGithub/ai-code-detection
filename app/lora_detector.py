from __future__ import annotations

from pathlib import Path
from typing import Any

from app.lora_text import format_lora_input


class LoraDetector:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        torch: Any,
        device: Any,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch
        self.device = device

    @classmethod
    def from_pretrained(cls, adapter_path: Path) -> "LoraDetector":
        try:
            import torch
            from peft import PeftConfig, PeftModel
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "A LoRA adapter is configured but optional dependencies are missing. "
                "Install .research/requirements-lora.txt."
            ) from error

        config = PeftConfig.from_pretrained(adapter_path)
        base_model_name = config.base_model_name_or_path
        if not base_model_name:
            raise ValueError(f"Adapter has no base model configured: {adapter_path}")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            num_labels=2,
            id2label={0: "human_authored", 1: "ai_generated"},
            label2id={"human_authored": 0, "ai_generated": 1},
        )
        model = PeftModel.from_pretrained(base_model, adapter_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        return cls(model, tokenizer, torch, device)

    def score(
        self,
        code: str,
        task_family: str,
        model_outputs: dict[str, Any],
        context_before: str = "",
        context_after: str = "",
    ) -> float:
        text = format_lora_input(
            code,
            task_family,
            model_outputs,
            context_before,
            context_after,
        )
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits
            probability = self.torch.softmax(logits, dim=-1)[0, 1].item()
        return min(1.0, max(0.0, float(probability)))
