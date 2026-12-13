from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request

from app.scoring import (
    STRATEGY_BENCHMARKS,
    load_char_model,
    score_clox,
    score_mod_clox,
)
from app.schemas import AnalyzeRequest

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clox_char_format_lr.joblib"
STRATEGY_CATALOG_PATH = Path(__file__).with_name("strategy_catalog.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.char_model = load_char_model(MODEL_PATH)
    yield


app = FastAPI(
    title="AI Code Detection Research API",
    version="0.1.0",
    description=(
        "Research-only code-style scores for Python programs and projects. "
        "Scores are not calibrated authorship probabilities."
    ),
    lifespan=lifespan,
)


@app.get("/healthz")
def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "model_artifact_loaded": hasattr(request.app.state, "char_model"),
    }


@app.get("/v1/models")
def models() -> dict[str, Any]:
    research_candidates = json.loads(STRATEGY_CATALOG_PATH.read_text())
    return {
        "clox": {
            "version": "clox-char-format-lr-v1",
            "scope": "Large Python codebases, scored file by file.",
            "benchmark": {
                "split": "repository-disjoint proxy set",
                "human_files": 140,
                "positive_labeled_files": 9,
                "accuracy": 0.966,
                "ai_f1": 0.762,
                "false_positive_rate": 0.029,
            },
        },
        "mod-clox": {
            "version": "mod-clox-candidate-strategies-v2",
            "scope": "Short Python DSA/lab programs.",
            "default_strategy": "all",
            "available_strategies": STRATEGY_BENCHMARKS,
            "research_candidates_over_80_accuracy": research_candidates,
        },
        "limitations": [
            "Benchmark positives include repository-level proxies, not verified per-file AI authorship.",
            "Several high-accuracy DSA rows are evaluation-only results from tiny source-transfer splits and do not have a packaged inference model.",
            "All returned scores are uncalibrated model scores, not reliable authorship probabilities.",
            "Do not use these scores as the sole basis for employment, academic, or disciplinary decisions.",
        ],
    }


@app.post("/v1/analyze")
def analyze(payload: AnalyzeRequest, request: Request) -> dict[str, Any]:
    char_model = request.app.state.char_model
    if payload.model == "mod-clox":
        return score_mod_clox(
            payload.code or "",
            char_model,
            payload.threshold,
            payload.strategy,
        )

    files = (
        [{"path": "<input>", "code": payload.code}]
        if payload.code is not None
        else [
            {"path": source.path, "code": source.code}
            for source in payload.files or []
        ]
    )
    return score_clox(files, char_model, payload.threshold)
