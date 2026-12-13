from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

TRUSTED_LABEL_SOURCES = {"verified_provenance", "author_attestation"}
TRAINABLE_LABELS = {"human_authored", "ai_generated"}
MIN_TRAINING_CONFIDENCE = 0.90


class ReviewStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS review_samples (
                    sample_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    task_family TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    code TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL REFERENCES review_samples(sample_id),
                    chunk_index INTEGER NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    code TEXT NOT NULL,
                    context_before TEXT NOT NULL,
                    context_after TEXT NOT NULL,
                    model_outputs_json TEXT NOT NULL,
                    UNIQUE(sample_id, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS review_labels (
                    label_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT NOT NULL REFERENCES review_chunks(chunk_id),
                    created_at TEXT NOT NULL,
                    target_label TEXT NOT NULL,
                    label_source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    evidence_reference TEXT,
                    note TEXT,
                    training_eligible INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS review_chunks_by_sample
                    ON review_chunks(sample_id, chunk_index);
                CREATE INDEX IF NOT EXISTS review_labels_by_chunk
                    ON review_labels(chunk_id, created_at);
                """
            )
        self.path.chmod(0o600)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def create_sample(
        self,
        sample: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> None:
        with self._connection() as db:
            db.execute(
                """
                INSERT INTO review_samples (
                    sample_id, created_at, model, source_id, group_id,
                    task_family, threshold, code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample["sample_id"],
                    sample["created_at"],
                    sample["model"],
                    sample["source_id"],
                    sample["group_id"],
                    sample["task_family"],
                    sample["threshold"],
                    sample["code"],
                ),
            )
            db.executemany(
                """
                INSERT INTO review_chunks (
                    chunk_id, sample_id, chunk_index, line_start, line_end,
                    code, context_before, context_after, model_outputs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["chunk_id"],
                        sample["sample_id"],
                        chunk["chunk_index"],
                        chunk["line_start"],
                        chunk["line_end"],
                        chunk["code"],
                        chunk["context_before"],
                        chunk["context_after"],
                        json.dumps(
                            chunk["model_outputs"],
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    )
                    for chunk in chunks
                ],
            )

    def add_label(self, chunk_id: str, label: dict[str, Any]) -> dict[str, Any] | None:
        eligible = (
            label["label_source"] in TRUSTED_LABEL_SOURCES
            and label["target_label"] in TRAINABLE_LABELS
            and label["confidence"] >= MIN_TRAINING_CONFIDENCE
        )
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as db:
            exists = db.execute(
                "SELECT 1 FROM review_chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            if exists is None:
                return None
            cursor = db.execute(
                """
                INSERT INTO review_labels (
                    chunk_id, created_at, target_label, label_source,
                    confidence, reviewer_id, evidence_reference, note,
                    training_eligible
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    created_at,
                    label["target_label"],
                    label["label_source"],
                    label["confidence"],
                    label["reviewer_id"],
                    label.get("evidence_reference"),
                    label.get("note"),
                    int(eligible),
                ),
            )
            label_id = cursor.lastrowid
        return {
            "label_id": label_id,
            "chunk_id": chunk_id,
            "created_at": created_at,
            **label,
            "training_eligible": eligible,
        }

    def get_sample(self, sample_id: str) -> dict[str, Any] | None:
        with self._connection() as db:
            sample = db.execute(
                """
                SELECT sample_id, created_at, model, source_id, group_id,
                    task_family, threshold, code
                FROM review_samples WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
            if sample is None:
                return None
            chunks = db.execute(
                """
                SELECT c.chunk_id, c.chunk_index, c.line_start, c.line_end,
                    c.code, c.context_before, c.context_after,
                    c.model_outputs_json,
                    (
                        SELECT json_object(
                            'label_id', l.label_id,
                            'created_at', l.created_at,
                            'target_label', l.target_label,
                            'label_source', l.label_source,
                            'confidence', l.confidence,
                            'reviewer_id', l.reviewer_id,
                            'evidence_reference', l.evidence_reference,
                            'note', l.note,
                            'training_eligible', l.training_eligible
                        )
                        FROM review_labels l
                        WHERE l.chunk_id = c.chunk_id
                        ORDER BY l.created_at DESC, l.label_id DESC
                        LIMIT 1
                    ) AS latest_label
                FROM review_chunks c
                WHERE c.sample_id = ?
                ORDER BY c.chunk_index
                """,
                (sample_id,),
            ).fetchall()
        result = dict(sample)
        result.pop("code")
        result["chunks"] = []
        for chunk in chunks:
            chunk_result = dict(chunk)
            chunk_result["model_outputs"] = json.loads(
                chunk_result.pop("model_outputs_json")
            )
            chunk_result["latest_label"] = (
                json.loads(chunk_result["latest_label"])
                if chunk_result["latest_label"]
                else None
            )
            result["chunks"].append(chunk_result)
        return result

    def list_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute(
                """
                SELECT s.sample_id, s.created_at, s.model, s.source_id,
                    s.group_id, s.task_family, COUNT(c.chunk_id) AS chunk_count,
                    SUM(
                        CASE WHEN NOT EXISTS (
                            SELECT 1 FROM review_labels l
                            WHERE l.chunk_id = c.chunk_id
                        ) THEN 1 ELSE 0 END
                    ) AS unlabeled_chunks
                FROM review_samples s
                JOIN review_chunks c ON c.sample_id = s.sample_id
                GROUP BY s.sample_id
                HAVING unlabeled_chunks > 0
                ORDER BY s.created_at
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
