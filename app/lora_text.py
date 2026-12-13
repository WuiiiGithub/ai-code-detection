from __future__ import annotations

from typing import Any


def format_lora_input(
    code: str,
    task_family: str,
    model_outputs: dict[str, Any],
    context_before: str = "",
    context_after: str = "",
) -> str:
    model_name = model_outputs.get("model", "unknown")
    strategies = model_outputs.get("strategies", {})
    score_parts = []
    for name in ("format_char_lr", "pure_stylo_lr", "char_stylo_mean"):
        candidate = strategies.get(name, {})
        score = candidate.get("ai_probability_estimate")
        rendered_score = f"{score:.6f}" if isinstance(score, (int, float)) else "unavailable"
        score_parts.append(f"{name}={rendered_score}")
    if not strategies:
        score = model_outputs.get("ai_probability_estimate")
        rendered_score = f"{score:.6f}" if isinstance(score, (int, float)) else "unavailable"
        score_parts.append(f"{model_name}_teacher_score={rendered_score}")
    context = ""
    if context_before:
        context += "Context before chunk:\n" + context_before + "\n"
    if context_after:
        context += "Context after chunk:\n" + context_after + "\n"
    return (
        f"Detection task: {model_name}\n"
        f"Task family: {task_family.strip() or 'unknown'}\n"
        "Teacher model scores (features, not labels): "
        + ", ".join(score_parts)
        + "\n"
        + context
        + "Source code chunk:\n"
        + code
    )
