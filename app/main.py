from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request

from app.lora_detector import LoraDetector
from app.review_capture import router as review_capture_router
from app.review_store import ReviewStore
from app.scoring import (
    STRATEGY_BENCHMARKS,
    load_char_model,
    score_clox,
    score_mod_clox,
)
from app.schemas import AnalyzeRequest

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clox_char_format_lr.joblib"
STRATEGY_CATALOG_PATH = Path(__file__).with_name("strategy_catalog.json")
DEFAULT_REVIEW_DB_PATH = Path(__file__).resolve().parents[1] / ".research" / "review.sqlite3"


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().casefold() in {"1", "true", "yes"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.char_model = load_char_model(MODEL_PATH)
    clox_adapter_path = os.getenv("CLOX_LORA_ADAPTER")
    mod_clox_adapter_path = os.getenv("MOD_CLOX_LORA_ADAPTER")
    app.state.clox_lora_detector = (
        LoraDetector.from_pretrained(Path(clox_adapter_path))
        if clox_adapter_path
        else None
    )
    app.state.mod_clox_lora_detector = (
        LoraDetector.from_pretrained(Path(mod_clox_adapter_path))
        if mod_clox_adapter_path
        else None
    )
    app.state.review_store = (
        ReviewStore(
            Path(os.getenv("RESEARCH_DB_PATH", str(DEFAULT_REVIEW_DB_PATH)))
        )
        if _enabled("ENABLE_RESEARCH_CAPTURE")
        else None
    )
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
app.include_router(review_capture_router)


@app.get("/healthz")
def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "model_artifact_loaded": hasattr(request.app.state, "char_model"),
    }


@app.get("/v1/models")
def models(request: Request) -> dict[str, Any]:
    research_candidates = json.loads(STRATEGY_CATALOG_PATH.read_text())
    return {
        "clox": {
            "version": "clox-char-format-lr-v1",
            "scope": "Large Python codebases, scored file by file.",
            "benchmark": {
                "status": "exploratory_proxy_evaluation_not_validated",
                "split": "repository-disjoint proxy set",
                "human_files": 140,
                "positive_labeled_files": 9,
                "positive_label_scope": "repository-level proxy, not file authorship",
                "training_support": "8 human and 8 AI-labeled calibration files",
                "performance_claim": None,
            },
        },
        "mod-clox": {
            "version": "mod-clox-candidate-strategies-v3",
            "scope": "Short Python DSA/lab programs.",
            "default_strategy": "all",
            "evaluation_status": "exploratory_source_and_task_limited",
            "selectable_strategies": [
                "all",
                *STRATEGY_BENCHMARKS,
                "lora_adapted",
            ],
            "available_strategies": STRATEGY_BENCHMARKS,
            "lora_adapted": {
                "configured": request.app.state.mod_clox_lora_detector is not None,
                "calibration_status": "uncalibrated",
                "training_eligibility": (
                    "verified provenance or author-attested labels only"
                ),
            },
            "research_candidates_over_80_accuracy": research_candidates,
        },
        "clox_lora_adapted": {
            "configured": request.app.state.clox_lora_detector is not None,
            "calibration_status": "uncalibrated",
        },
        "research_capture": {
            "enabled": request.app.state.review_store is not None,
            "storage": "local SQLite; code is stored for review",
        },
        "limitations": [
            "No published benchmark metric in this API is a validated estimate of real-world authorship performance.",
            "The clox character n-gram LR was fitted using only 8 human and 8 AI-labeled calibration files; its prior 96.6% accuracy result is withdrawn as a performance claim.",
            "Repository-level AI labels are not verified per-file authorship labels; the clox repository-disjoint test has only 9 positive files from 2 repositories.",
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
            lora_detector=request.app.state.mod_clox_lora_detector,
            task_family=payload.task_family,
        )

    files = (
        [{"path": "<input>", "code": payload.code}]
        if payload.code is not None
        else [
            {"path": source.path, "code": source.code}
            for source in payload.files or []
        ]
    )
    return score_clox(
        files,
        char_model,
        payload.threshold,
        lora_detector=request.app.state.clox_lora_detector,
        task_family=payload.task_family,
    )
