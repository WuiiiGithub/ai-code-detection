from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request

from app.scoring import load_char_model, score_clox, score_mod_clox
from app.schemas import CodePayload, ModCloxStrategy

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clox_char_format_lr.joblib"

MODEL_PARAMETERS = {
    "clox": {
        "id": "clox",
        "purpose": "Python project and multi-file code scoring.",
        "query_parameters": {
            "model": {"type": "string", "required": True, "value": "clox"},
            "threshold": {
                "type": "number",
                "required": True,
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
        "body": {
            "code": "string, or files: [{path: string, code: string}]",
        },
    },
    "mod-clox": {
        "id": "mod-clox",
        "purpose": "Short Python DSA and lab programs.",
        "query_parameters": {
            "model": {"type": "string", "required": True, "value": "mod-clox"},
            "threshold": {
                "type": "number",
                "required": True,
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "strategy": {
                "type": "string",
                "required": False,
                "default": "all",
                "choices": [
                    "all",
                    "format_char_lr",
                    "pure_stylo_lr",
                    "char_stylo_mean",
                ],
            },
            "task_family": {"type": "string", "required": False, "default": "unknown"},
        },
        "body": {"code": "string"},
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.char_model = load_char_model(MODEL_PATH)
    yield


app = FastAPI(
    title="Clox API",
    version="0.2.0",
    description="Code scoring API. Submit code in the body and options as query parameters.",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.get("/api/v1/models")
def models(
    model: Literal["clox", "mod-clox"] | None = Query(default=None),
) -> dict:
    if model is not None:
        return {"models": [MODEL_PARAMETERS[model]]}
    return {"models": list(MODEL_PARAMETERS.values())}


@app.post("/api/v1/analyze")
def analyze(
    request: Request,
    payload: CodePayload,
    model: Literal["clox", "mod-clox"] = Query(...),
    threshold: float = Query(..., ge=0.0, le=1.0),
    strategy: ModCloxStrategy = Query(default="all"),
    task_family: str = Query(default="unknown", max_length=120),
) -> dict:
    if model == "mod-clox":
        if payload.code is None or payload.files is not None:
            raise HTTPException(
                status_code=422,
                detail="mod-clox requires one Python program in the code field.",
            )
        return score_mod_clox(
            payload.code,
            request.app.state.char_model,
            threshold,
            strategy,
            task_family=task_family,
        )

    if strategy != "all":
        raise HTTPException(
            status_code=422,
            detail="strategy selection is only supported by mod-clox.",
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
        request.app.state.char_model,
        threshold,
    )
