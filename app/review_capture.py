from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request

from app.review_schemas import ReviewLabelRequest, ReviewSampleRequest
from app.review_store import ReviewStore
from app.scoring import score_clox, score_mod_clox

router = APIRouter()
MIN_REVIEW_CHUNK_LINES = 12
MAX_REVIEW_CHUNKS = 250


def _get_store(request: Request) -> ReviewStore:
    store = getattr(request.app.state, "review_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Research capture is disabled. Enable it only for a trusted, "
                "local deployment."
            ),
        )
    return store


def _chunk_source(
    code: str,
    chunk_size_lines: int,
    overlap_lines: int,
    context_lines: int,
) -> list[dict[str, Any]]:
    lines = code.splitlines()
    if not lines:
        lines = [code]
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(lines):
        end = min(start + chunk_size_lines, len(lines))
        if (
            chunks
            and end == len(lines)
            and end - start < MIN_REVIEW_CHUNK_LINES
        ):
            chunks[-1]["line_end"] = len(lines)
            chunks[-1]["code"] = "\n".join(lines[chunks[-1]["line_start"] - 1 :])
            chunks[-1]["context_after"] = ""
            break
        if len(chunks) >= MAX_REVIEW_CHUNKS:
            raise HTTPException(
                status_code=413,
                detail=f"Review capture is limited to {MAX_REVIEW_CHUNKS} chunks.",
            )
        chunks.append(
            {
                "line_start": start + 1,
                "line_end": end,
                "code": "\n".join(lines[start:end]),
                "context_before": "\n".join(
                    lines[max(0, start - context_lines) : start]
                ),
                "context_after": "\n".join(
                    lines[end : min(len(lines), end + context_lines)]
                ),
            }
        )
        if end == len(lines):
            break
        start = end - overlap_lines
    return chunks


@router.post("/v1/review-samples")
def create_review_sample(
    payload: ReviewSampleRequest,
    request: Request,
) -> dict[str, Any]:
    store = _get_store(request)
    sample_id = uuid4().hex
    chunks = _chunk_source(
        payload.code,
        payload.chunk_size_lines,
        payload.overlap_lines,
        payload.context_lines,
    )
    char_model = request.app.state.char_model
    lora_detector = getattr(
        request.app.state,
        (
            "mod_clox_lora_detector"
            if payload.model == "mod-clox"
            else "clox_lora_detector"
        ),
        None,
    )
    stored_chunks = []
    for index, chunk in enumerate(chunks):
        if payload.model == "mod-clox":
            model_outputs = score_mod_clox(
                chunk["code"],
                char_model,
                payload.threshold,
                payload.strategy,
                lora_detector=lora_detector,
                task_family=payload.task_family,
                context_before=chunk["context_before"],
                context_after=chunk["context_after"],
            )
        else:
            model_outputs = score_clox(
                [{"path": f"chunk-{index + 1}.py", "code": chunk["code"]}],
                char_model,
                payload.threshold,
                lora_detector=lora_detector,
                task_family=payload.task_family,
                context_before=chunk["context_before"],
                context_after=chunk["context_after"],
            )
        stored_chunks.append(
            {
                **chunk,
                "chunk_id": uuid4().hex,
                "chunk_index": index,
                "model_outputs": model_outputs,
            }
        )

    sample = {
        "sample_id": sample_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": payload.model,
        "source_id": payload.source_id,
        "group_id": payload.group_id,
        "task_family": payload.task_family,
        "threshold": payload.threshold,
        "code": payload.code,
    }
    store.create_sample(sample, stored_chunks)
    result = store.get_sample(sample_id)
    if result is None:
        raise RuntimeError("Review sample was saved but could not be retrieved.")
    return result


@router.get("/v1/review-queue")
def review_queue(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    store = _get_store(request)
    return {"samples": store.list_pending(limit)}


@router.get("/v1/review-samples/{sample_id}")
def get_review_sample(sample_id: str, request: Request) -> dict[str, Any]:
    result = _get_store(request).get_sample(sample_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Review sample not found.")
    return result


@router.post("/v1/review-chunks/{chunk_id}/labels")
def label_review_chunk(
    chunk_id: str,
    payload: ReviewLabelRequest,
    request: Request,
) -> dict[str, Any]:
    result = _get_store(request).add_label(chunk_id, payload.model_dump())
    if result is None:
        raise HTTPException(status_code=404, detail="Review chunk not found.")
    return result
