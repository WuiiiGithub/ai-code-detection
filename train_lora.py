#!/usr/bin/env python3
"""Train an optional, task-specific LoRA adapter from reviewed labels."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parent

from app.lora_text import format_lora_input  # noqa: E402
from app.review_store import (  # noqa: E402
    MIN_TRAINING_CONFIDENCE,
    TRAINABLE_LABELS,
    TRUSTED_LABEL_SOURCES,
)

DEFAULT_DATABASE = REPOSITORY_ROOT / ".research" / "review.sqlite3"
MIN_GROUPS_PER_CLASS = 5
TRAINING_SEED = 42
LABEL_IDS = {"human_authored": 0, "ai_generated": 1}


def load_examples(database: Path, model_name: str) -> list[dict[str, Any]]:
    if not database.is_file():
        raise RuntimeError(
            f"Review database not found: {database}. Collect and label review "
            "samples before training."
        )
    with sqlite3.connect(database) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT c.code, c.context_before, c.context_after,
                c.model_outputs_json, s.task_family, s.group_id,
                l.target_label, l.label_source, l.confidence
            FROM review_labels l
            JOIN review_chunks c ON c.chunk_id = l.chunk_id
            JOIN review_samples s ON s.sample_id = c.sample_id
            WHERE l.label_id = (
                SELECT latest.label_id
                FROM review_labels latest
                WHERE latest.chunk_id = l.chunk_id
                ORDER BY latest.created_at DESC, latest.label_id DESC
                LIMIT 1
            )
            AND l.label_source IN ('verified_provenance', 'author_attestation')
            AND l.target_label IN ('human_authored', 'ai_generated')
            AND l.confidence >= ?
            AND l.training_eligible = 1
            AND s.model = ?
            AND length(trim(c.code)) > 0
            AND length(trim(s.group_id)) > 0
            """,
            (MIN_TRAINING_CONFIDENCE, model_name),
        ).fetchall()

    examples = []
    for row in rows:
        if row["label_source"] not in TRUSTED_LABEL_SOURCES:
            continue
        if row["target_label"] not in TRAINABLE_LABELS:
            continue
        model_outputs = json.loads(row["model_outputs_json"])
        examples.append(
            {
                "text": format_lora_input(
                    row["code"],
                    row["task_family"],
                    model_outputs,
                    row["context_before"],
                    row["context_after"],
                ),
                "label": LABEL_IDS[row["target_label"]],
                "group_id": row["group_id"],
                "target_label": row["target_label"],
                "label_source": row["label_source"],
            }
        )
    return examples


def grouped_split(
    examples: list[dict[str, Any]],
    group_splitter: Any,
) -> tuple[list[int], list[int]]:
    validate_group_counts(examples)

    labels = [example["label"] for example in examples]
    groups = [example["group_id"] for example in examples]
    for train_indices, validation_indices in group_splitter(
        n_splits=100,
        test_size=0.25,
        random_state=42,
    ).split(examples, labels, groups):
        train_labels = {labels[index] for index in train_indices}
        validation_labels = {labels[index] for index in validation_indices}
        train_groups = {groups[index] for index in train_indices}
        validation_groups = {groups[index] for index in validation_indices}
        if (
            train_labels == {0, 1}
            and validation_labels == {0, 1}
            and train_groups.isdisjoint(validation_groups)
        ):
            return list(train_indices), list(validation_indices)
    raise RuntimeError(
        "Could not create a grouped holdout containing both classes. Add "
        "independent groups for both labels; do not fall back to chunk-level splits."
    )


def validate_group_counts(examples: list[dict[str, Any]]) -> None:
    class_groups: dict[int, set[str]] = defaultdict(set)
    for example in examples:
        class_groups[example["label"]].add(example["group_id"])
    insufficient = {
        "human_authored": len(class_groups[0]),
        "ai_generated": len(class_groups[1]),
    }
    if any(count < MIN_GROUPS_PER_CLASS for count in insufficient.values()):
        raise RuntimeError(
            "Refusing LoRA training: need at least "
            f"{MIN_GROUPS_PER_CLASS} distinct groups per class, found "
            f"{insufficient}. Collect independent, verified sources first."
        )


def classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[1],
        average=None,
        zero_division=0,
    )
    negative_count = int(matrix[0].sum())
    return {
        "examples": len(labels),
        "accuracy": float((matrix[0, 0] + matrix[1, 1]) / max(1, len(labels))),
        "ai_precision": float(precision[0]),
        "ai_recall": float(recall[0]),
        "ai_f1": float(f1[0]),
        "false_positive_rate": float(matrix[0, 1] / max(1, negative_count)),
        "confusion_matrix_human_ai": matrix.tolist(),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    examples = load_examples(args.database, args.model)
    if not examples:
        raise RuntimeError(
            "No eligible targets found. Only binary labels with at least "
            f"{MIN_TRAINING_CONFIDENCE:.2f} confidence from verified_provenance "
            "or author_attestation are eligible; model scores and inferred "
            "labels are never training targets."
        )
    validate_group_counts(examples)

    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from sklearn.model_selection import GroupShuffleSplit
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Training dependencies are missing. Install "
            "requirements-lora.txt in an isolated environment."
        ) from error

    train_indices, validation_indices = grouped_split(examples, GroupShuffleSplit)
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty: {args.output}. Choose a new path "
            "to preserve previous adapters."
        )
    args.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(TRAINING_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TRAINING_SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "human_authored", 1: "ai_generated"},
        label2id={"human_authored": 0, "ai_generated": 1},
    )
    base_model.config.problem_type = "single_label_classification"
    model = get_peft_model(
        base_model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
        ),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class EncodedExamples(Dataset):
        def __init__(self, indices: list[int]) -> None:
            self.rows = [examples[index] for index in indices]
            self.encoded = tokenizer(
                [row["text"] for row in self.rows],
                truncation=True,
                max_length=512,
            )

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return {
                name: self.encoded[name][index]
                for name in self.encoded
            } | {"label": self.rows[index]["label"]}

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([row.pop("label") for row in batch], dtype=torch.long)
        encoded = tokenizer.pad(batch, return_tensors="pt")
        encoded["labels"] = labels
        return {name: tensor.to(device) for name, tensor in encoded.items()}

    train_loader = DataLoader(
        EncodedExamples(train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(TRAINING_SEED),
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        EncodedExamples(validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )

    best_key = (-1.0, -1.0)
    best_metrics: dict[str, Any] | None = None
    validation_labels = [
        examples[index]["label"] for index in validation_indices
    ]
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            optimizer.step()

        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in validation_loader:
                labels = batch.pop("labels")
                logits = model(**batch).logits
                predictions.extend(logits.argmax(dim=-1).cpu().tolist())
                batch["labels"] = labels
        metrics = classification_metrics(validation_labels, predictions)
        key = (metrics["ai_f1"], -metrics["false_positive_rate"])
        if key > best_key:
            best_key = key
            best_metrics = metrics | {"selected_epoch": epoch + 1}
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)

    if best_metrics is None:
        raise RuntimeError("Training completed without a validation result.")

    group_counts = Counter(
        example["group_id"] for example in examples
    )
    metadata = {
        "detection_model": args.model,
        "base_model": args.base_model,
        "training_seed": TRAINING_SEED,
        "adapter_type": "LoRA sequence classifier",
        "training_examples": len(train_indices),
        "validation_examples": len(validation_indices),
        "training_label_counts": dict(
            Counter(examples[index]["target_label"] for index in train_indices)
        ),
        "validation_metrics": best_metrics,
        "validation_groups": sorted(
            {examples[index]["group_id"] for index in validation_indices}
        ),
        "training_groups": sorted(
            {examples[index]["group_id"] for index in train_indices}
        ),
        "all_group_sample_counts": dict(group_counts),
        "label_sources": sorted(TRUSTED_LABEL_SOURCES),
        "minimum_label_confidence": MIN_TRAINING_CONFIDENCE,
        "teacher_scores_are_features_not_targets": True,
        "probabilities_calibrated": False,
        "warning": (
            "A small grouped holdout is not evidence of deployment reliability. "
            "Do not use this adapter as sole evidence for consequential decisions."
        ),
    }
    (args.output / "training_report.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["clox", "mod-clox"], default="mod-clox")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-model", default="microsoft/codebert-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    if args.output is None:
        args.output = (
            REPOSITORY_ROOT
            / ".research"
            / "adapters"
            / f"{args.model}-lora"
        )
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive.")
    return args


if __name__ == "__main__":
    try:
        report = train(parse_args())
    except (RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"Training refused: {error}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(report, indent=2))
