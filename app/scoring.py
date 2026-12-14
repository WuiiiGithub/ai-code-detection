from __future__ import annotations

import ast
import io
import math
import re
import textwrap
import tokenize
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

MIN_CLOX_CHARS = 100
MIN_MOD_CLOX_LINES = 12

STRATEGY_BENCHMARKS = {
    "format_char_lr": {
        "evaluation_threshold": 0.50,
        "evaluations": [
            {
                "dataset": "Python DSA corpus",
                "human_support": 114,
                "positive_support": 20,
                "accuracy": 0.866,
                "ai_f1": 0.438,
                "false_positive_rate": 0.044,
            },
            {
                "dataset": "Extended DSA",
                "human_support": 114,
                "positive_support": 28,
                "accuracy": 0.866,
                "ai_f1": 0.596,
                "false_positive_rate": 0.044,
            },
        ],
    },
    "pure_stylo_lr": {
        "evaluation_threshold": 0.60,
        "evaluations": [
            {
                "dataset": "Python DSA corpus",
                "human_support": 114,
                "positive_support": 20,
                "accuracy": 0.888,
                "ai_f1": 0.400,
                "false_positive_rate": 0.000,
            },
            {
                "dataset": "Extended DSA",
                "human_support": 114,
                "positive_support": 28,
                "accuracy": 0.852,
                "ai_f1": 0.400,
                "false_positive_rate": 0.000,
            },
        ],
    },
    "char_stylo_mean": {
        "evaluation_threshold": 0.50,
        "evaluations": [
            {
                "dataset": "Python DSA corpus",
                "human_support": 114,
                "positive_support": 20,
                "accuracy": 0.933,
                "ai_f1": 0.727,
                "false_positive_rate": 0.009,
            },
            {
                "dataset": "Extended DSA",
                "human_support": 114,
                "positive_support": 28,
                "accuracy": 0.901,
                "ai_f1": 0.682,
                "false_positive_rate": 0.009,
            },
        ],
    },
}

STYLO_WEIGHTS = {
    "type_ratio": 1.3688,
    "fstrings": 0.9851,
    "broad_exc": 0.6174,
    "comps": 0.5820,
    "doc_ratio": -0.8376,
    "cmt_ratio": -0.2291,
    "has_todo": -0.5213,
    "cv_len": -0.1347,
    "entropy": 0.3224,
    "indent_c": 0.3752,
}
STYLO_BIAS = -0.9963


def load_char_model(path: Path) -> dict[str, Any]:
    from joblib import load

    payload = load(path)
    if not isinstance(payload, dict) or not {
        "vectorizer",
        "classifier",
        "threshold",
    }.issubset(payload):
        raise ValueError(f"Invalid model artifact: {path}")
    if 1 not in list(payload["classifier"].classes_):
        raise ValueError(f"Model artifact has no positive class: {path}")
    return payload


def normalize_formatting(code: str) -> str:
    try:
        tree = ast.parse(textwrap.dedent(code).strip())
        normalized = ast.unparse(tree)
        return normalized.strip()
    except (SyntaxError, ValueError, RecursionError):
        return textwrap.dedent(code).strip()


def _char_probability(code: str, model: dict[str, Any]) -> float:
    normalized = normalize_formatting(code)
    matrix = model["vectorizer"].transform([normalized])
    classes = list(model["classifier"].classes_)
    positive_index = classes.index(1)
    probability = float(model["classifier"].predict_proba(matrix)[0][positive_index])
    return min(1.0, max(0.0, probability))


def _comment_diagnostics(code: str) -> dict[str, Any]:
    lines = [line for line in code.splitlines() if line.strip()]
    comment_lines = [line for line in lines if line.lstrip().startswith("#")]
    return {
        "non_empty_lines": len(lines),
        "full_line_comments": len(comment_lines),
        "comment_line_ratio": len(comment_lines) / max(1, len(lines)),
        "comment_char_ratio": sum(len(line.strip()) for line in comment_lines)
        / max(1, len(code)),
        "character_model_comment_handling": (
            "AST formatting normalization removes comments"
        ),
        "stylometric_comment_ratio_weight": STYLO_WEIGHTS["cmt_ratio"],
    }


def _entropy(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    return -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )


def _python_tokens(code: str) -> list[str]:
    tokens: list[str] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type not in {
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.NEWLINE,
                tokenize.NL,
                tokenize.COMMENT,
                tokenize.ENCODING,
            } and token.string:
                tokens.append(token.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    return tokens


def _indentation_consistency(lines: list[str]) -> float:
    levels = [
        len(line) - len(line.lstrip(" "))
        for line in lines
        if line.strip() and len(line) > len(line.lstrip(" "))
    ]
    if not levels:
        return 0.0
    return sum(level % 4 == 0 for level in levels) / len(levels)


def _stylometric_probability(code: str) -> float | None:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None

    lines = [line for line in code.splitlines() if line.strip()]
    line_count = len(lines)
    if line_count < MIN_MOD_CLOX_LINES:
        return None

    lengths = [len(line.rstrip()) for line in lines]
    mean_length = fmean(lengths)
    std_length = math.sqrt(
        sum((length - mean_length) ** 2 for length in lengths) / line_count
    )
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    args = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.arg)
    ]
    typed_args = sum(arg.annotation is not None for arg in args)
    typed_returns = sum(function.returns is not None for function in functions)
    total_comprehensions = sum(
        isinstance(
            node,
            (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp),
        )
        for node in ast.walk(tree)
    )
    broad_exceptions = sum(
        isinstance(node, ast.ExceptHandler)
        and (
            node.type is None
            or isinstance(node.type, ast.Name)
            and node.type.id in {"Exception", "BaseException"}
        )
        for node in ast.walk(tree)
    )
    fstring_count = sum(
        isinstance(node, ast.JoinedStr) for node in ast.walk(tree)
    )
    docstring_count = sum(bool(ast.get_docstring(function)) for function in functions)
    comment_lines = sum(line.strip().startswith("#") for line in lines)
    has_todo = re.search(
        r"#\s*(TODO|FIXME|HACK|XXX)\b", code, re.IGNORECASE
    ) is not None

    features = {
        "type_ratio": (typed_args + typed_returns)
        / max(1, len(args) + len(functions)),
        "fstrings": min(1.0, fstring_count / line_count * 10),
        "broad_exc": min(1.0, broad_exceptions / line_count * 20),
        "comps": min(1.0, total_comprehensions / line_count * 20),
        "doc_ratio": docstring_count / max(1, len(functions)),
        "cmt_ratio": comment_lines / line_count,
        "has_todo": float(has_todo),
        "cv_len": std_length / max(1.0, mean_length),
        "entropy": _entropy(_python_tokens(code)) / 8.0,
        "indent_c": _indentation_consistency(lines),
    }
    logit = sum(STYLO_WEIGHTS[name] * features[name] for name in STYLO_WEIGHTS)
    logit += STYLO_BIAS
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))


def score_mod_clox(
    code: str,
    model: dict[str, Any],
    threshold: float,
    strategy: str = "all",
    lora_detector: Any | None = None,
    task_family: str = "unknown",
    context_before: str = "",
    context_after: str = "",
) -> dict[str, Any]:
    char_probability = _char_probability(code, model)
    style_probability = _stylometric_probability(code)
    component_scores = {
        "format_char_lr": char_probability,
        "pure_stylo_lr": style_probability,
        "char_stylo_mean": (
            (char_probability + style_probability) / 2.0
            if style_probability is not None
            else None
        ),
    }
    candidates = {}
    for candidate_name, score in component_scores.items():
        candidates[candidate_name] = {
            "status": "scored" if score is not None else "insufficient_evidence",
            "ai_probability_estimate": score,
            "human_probability_estimate": 1.0 - score if score is not None else None,
            "prediction": (
                ("AI-like" if score >= threshold else "human-like")
                if score is not None
                else None
            ),
            "threshold": threshold,
            "benchmark": STRATEGY_BENCHMARKS[candidate_name],
        }

    lora_probability = (
        lora_detector.score(
            code,
            task_family,
            {"model": "mod-clox", "strategies": candidates},
            context_before,
            context_after,
        )
        if lora_detector is not None
        else None
    )
    candidates["lora_adapted"] = {
        "status": "scored" if lora_probability is not None else "not_configured",
        "ai_probability_estimate": lora_probability,
        "human_probability_estimate": (
            1.0 - lora_probability if lora_probability is not None else None
        ),
        "prediction": (
            ("AI-like" if lora_probability >= threshold else "human-like")
            if lora_probability is not None
            else None
        ),
        "threshold": threshold,
        "benchmark": None,
        "calibration_status": "uncalibrated",
    }

    selected_strategy = "char_stylo_mean" if strategy == "all" else strategy
    selected = candidates[selected_strategy]
    probability = selected["ai_probability_estimate"]
    status = selected["status"]
    predictions = [
        candidate["prediction"]
        for candidate in candidates.values()
        if candidate["prediction"] is not None
    ]
    distinct_predictions = set(predictions)
    if not distinct_predictions:
        consensus = "insufficient_evidence"
    elif len(distinct_predictions) == 1:
        consensus = f"unanimous_{predictions[0].replace('-', '_')}"
    else:
        consensus = "mixed"
    return {
        "model": "mod-clox",
        "model_version": "mod-clox-candidate-strategies-v3",
        "status": status,
        "task_family": task_family,
        "requested_strategy": strategy,
        "selected_strategy": selected_strategy,
        "ai_probability_estimate": probability,
        "human_probability_estimate": (
            1.0 - probability if probability is not None else None
        ),
        "prediction": selected["prediction"],
        "threshold": threshold,
        "calibration_status": "uncalibrated",
        "strategy_consensus": consensus,
        "strategies": candidates,
        "comment_diagnostics": _comment_diagnostics(code),
        "evidence": {
            "char_format_lr_score": char_probability,
            "stylometric_score": style_probability,
            "stylometric_comment_ratio_weight": STYLO_WEIGHTS["cmt_ratio"],
            "char_model_comment_handling": (
                "AST formatting normalization removes comments"
            ),
            "combination": (
                "arithmetic mean of character-LR and stylometric scores"
                if style_probability is not None
                else "hybrid unavailable because stylometric evidence is insufficient"
            ),
            "required_non_empty_lines_for_stylo": MIN_MOD_CLOX_LINES,
        },
    }


def score_clox(
    files: list[dict[str, str]],
    model: dict[str, Any],
    threshold: float,
    lora_detector: Any | None = None,
    task_family: str = "unknown",
    context_before: str = "",
    context_after: str = "",
) -> dict[str, Any]:
    preprocessing = {
        "applied": "python_ast_unparse",
        "details": (
            "Parse Python and unparse its AST before character n-gram scoring; "
            "comments and source formatting are discarded."
        ),
        "fallback": (
            "Dedent and trim source if normalization fails; files rejected by "
            "the Python parser are not scored."
        ),
        "evaluation_status": "exploratory_unvalidated",
    }
    results: list[dict[str, Any]] = []
    scored_probabilities: list[float] = []
    lora_probabilities: list[float] = []

    for file in files:
        path = file["path"]
        code = file["code"]
        suffix = Path(path).suffix.casefold()
        if suffix and suffix not in {".py", ".pyi"}:
            results.append(
                {
                    "path": path,
                    "status": "unsupported_language",
                    "ai_probability_estimate": None,
                }
            )
            continue
        if len(code.strip()) < MIN_CLOX_CHARS:
            results.append(
                {
                    "path": path,
                    "status": "insufficient_evidence",
                    "ai_probability_estimate": None,
                }
            )
            continue
        try:
            ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            results.append(
                {
                    "path": path,
                    "status": "unsupported_or_unparseable_python",
                    "ai_probability_estimate": None,
                }
            )
            continue
        probability = _char_probability(code, model)
        scored_probabilities.append(probability)
        file_result = {
            "path": path,
            "status": "scored",
            "ai_probability_estimate": probability,
            "prediction": "AI-like" if probability >= threshold else "human-like",
        }
        if lora_detector is not None:
            lora_probability = lora_detector.score(
                code,
                task_family,
                {
                    "model": "clox",
                    "ai_probability_estimate": probability,
                },
                context_before,
                context_after,
            )
            lora_probabilities.append(lora_probability)
            file_result["lora_adapted"] = {
                "status": "scored",
                "ai_probability_estimate": lora_probability,
                "prediction": (
                    "AI-like" if lora_probability >= threshold else "human-like"
                ),
                "threshold": threshold,
                "calibration_status": "uncalibrated",
            }
        else:
            file_result["lora_adapted"] = {
                "status": "not_configured",
                "ai_probability_estimate": None,
                "prediction": None,
                "threshold": threshold,
                "calibration_status": "uncalibrated",
            }
        results.append(file_result)

    lora_probability = (
        fmean(lora_probabilities) if lora_probabilities else None
    )
    lora_result = {
        "status": (
            "scored"
            if lora_probability is not None
            else "not_configured"
            if lora_detector is None
            else "insufficient_evidence"
        ),
        "ai_probability_estimate": lora_probability,
        "human_probability_estimate": (
            1.0 - lora_probability if lora_probability is not None else None
        ),
        "prediction": (
            ("AI-like" if lora_probability >= threshold else "human-like")
            if lora_probability is not None
            else None
        ),
        "threshold": threshold,
        "calibration_status": "uncalibrated",
        "scored_files": len(lora_probabilities),
    }
    if not scored_probabilities:
        return {
            "model": "clox",
            "model_version": "clox-char-format-lr-v1",
            "status": "insufficient_evidence",
            "ai_probability_estimate": None,
            "human_probability_estimate": None,
            "prediction": None,
            "threshold": threshold,
            "calibration_status": "uncalibrated",
            "preprocessing": preprocessing,
            "scored_files": 0,
            "lora_adapted": lora_result,
            "files": results,
        }

    probability = fmean(scored_probabilities)
    return {
        "model": "clox",
        "model_version": "clox-char-format-lr-v1",
        "status": "scored",
        "ai_probability_estimate": probability,
        "human_probability_estimate": 1.0 - probability,
        "prediction": "AI-like" if probability >= threshold else "human-like",
        "threshold": threshold,
        "calibration_status": "uncalibrated",
        "preprocessing": preprocessing,
        "aggregation": (
            "arithmetic mean of per-file model scores; not calibrated as a "
            "project-level posterior"
        ),
        "scored_files": len(scored_probabilities),
        "lora_adapted": lora_result,
        "files": results,
    }
