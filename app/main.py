from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request

from app.scoring import load_char_model, score_clox, score_mod_clox
from app.schemas import AnalyzeRequest

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clox_char_format_lr.joblib"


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
            "version": "mod-clox-char-stylo-v1",
            "scope": "Short Python DSA/lab programs with at least 12 non-empty lines.",
            "benchmark": {
                "split": "Python DSA corpus",
                "human_examples": 114,
                "positive_labeled_examples": 20,
                "accuracy": 0.933,
                "ai_f1": 0.727,
                "false_positive_rate": 0.009,
            },
        },
        "limitations": [
            "Benchmark positives include repository-level proxies, not verified per-file AI authorship.",
            "All returned scores are uncalibrated model scores, not reliable authorship probabilities.",
            "Do not use these scores as the sole basis for employment, academic, or disciplinary decisions.",
        ],
    }


@app.post("/v1/analyze")
def analyze(payload: AnalyzeRequest, request: Request) -> dict[str, Any]:
    char_model = request.app.state.char_model
    if payload.model == "mod-clox":
        return score_mod_clox(payload.code or "", char_model)

    files = (
        [{"path": "<input>", "code": payload.code}]
        if payload.code is not None
        else [
            {"path": source.path, "code": source.code}
            for source in payload.files or []
        ]
    )
    return score_clox(files, char_model)
