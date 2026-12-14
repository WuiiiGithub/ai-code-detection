# AI Code Detection Research API

This repository exposes two separate Python scoring profiles:

- **`clox`**: AST-format-normalized character n-gram logistic regression for large Python projects. It scores each file and returns the arithmetic mean across scored files; this small-data research score has no validated performance claim.
- **`mod-clox`**: the tested character-LR plus stylometric hybrid for short Python DSA/lab programs. The stylometric component requires at least 12 non-empty lines; otherwise the API abstains instead of inventing a hybrid score.

The two modes are selected explicitly in each request; they are not one universal detector. The service never executes submitted code.
Python 3.10+ is required; unsupported or unparseable files are excluded rather than scored.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API.

## API

`POST /v1/analyze` requires a `threshold` from `0.0` to `1.0`. It changes only the returned `prediction`, not the underlying score. `mod-clox` accepts a selectable strategy; use `all` to compare each packaged candidate. `clox` accepts one source string or multiple files.

Short program:

```json
{
  "model": "mod-clox",
  "threshold": 0.4,
  "strategy": "all",
  "code": "def solve():\n    ..."
}
```

Project:

```json
{
  "model": "clox",
  "threshold": 0.5,
  "files": [
    {"path": "src/main.py", "code": "def main():\n    ..."},
    {"path": "src/helpers.py", "code": "def helper():\n    ..."}
  ]
}
```

Responses include `ai_probability_estimate`, `human_probability_estimate`, `prediction`, the request threshold, `calibration_status`, model-specific evidence, and candidate agreement. `clox` responses identify the AST normalization applied before scoring. With `strategy: "all"`, `mod-clox` returns `format_char_lr`, `pure_stylo_lr`, `char_stylo_mean`, and `lora_adapted`; the LoRA candidate is explicitly `not_configured` until a locally trained adapter is loaded. It also reports comment density and the known comment handling of each feature family. If a program is too short for the stylometric model, affected strategy outputs are `insufficient_evidence`. `GET /v1/models` marks historical benchmark candidates as exploratory; they are not validated inference claims.

## Performance status

**There is no validated real-world accuracy claim for either model.** Earlier headline metrics are withdrawn as evidence of deployment performance. In particular, the `clox` result of 96.6% accuracy came from 140 historical human files and only 9 positive files labeled by repository-level AI provenance (from 2 repositories); those labels do not establish authorship of each file. The fitted character n-gram logistic model used only 8 human and 8 AI-labeled calibration files. This is too little and too confounded to support a reliable performance claim. `/v1/models` now marks the evaluation exploratory and omits that headline accuracy.

The DSA reports also contain small, source-dependent or task-dependent comparisons. For example, the reported Python DSA hybrid evaluation used 114 human and 20 AI-labeled examples; direct-source transfer rows used only 10-13 positive examples and reused historical human controls. Treat these numbers as leads for further study, not expected accuracy or evidence about individual authorship.

`mod-clox` retains the Char+Stylo candidate from the general Python DSA corpus rather than promoting the higher-scoring direct ChatGPT/Gemini transfer rows. The shared character model was trained from only 8 pre-2020 human files and 8 AI-labeled calibration files; this is a research prototype, not a production-grade training set.

The sample verbose-comment BFS case exposed a root cause: AST formatting normalization removes comments before character-LR scoring, while the stylometric component gives comment ratio a negative coefficient (`-0.2291`). Thus verbose comments do not help the current score and can push the style score downward. The API now returns comment diagnostics and every packaged strategy separately rather than hiding this disagreement. Do not tune a threshold to one example and interpret it as validated performance.

For that exact example, the hybrid score is about `0.428`: with request threshold `0.40`, character LR and the hybrid say `AI-like` while pure stylometry says `human-like`; at the benchmark threshold `0.50`, all three say `human-like`. This is a documented false negative at the evaluated operating point, not a claim that the model now reliably detects such code.

## Probability and high-stakes limitations

The returned values are **uncalibrated model scores**, not validated probabilities that a person used AI. The `clox` multi-file value is an arithmetic mean of file scores and is not calibrated as a project-level posterior. AI assistance, human copying, shared templates, refactoring, and formatting can all produce overlapping code patterns.

Use the API for research or cautious triage only. Do not use its scores as the sole basis for employment, academic, or disciplinary decisions. Require independent evidence, human review, a meaningful appeal process, and representative validation before any consequential use.

## Local review and feedback workflow

The optional review-capture API chunks submitted source with line spans and surrounding context, scores each chunk, and stores the source plus scores in local SQLite. It is **disabled by default**, has no authentication, and is for a trusted local instance only:

```bash
ENABLE_RESEARCH_CAPTURE=true \
RESEARCH_DB_PATH=.research/review.sqlite3 \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`POST /v1/review-samples` accepts the selected model, `code`, `source_id`, `group_id`, `task_family`, `threshold`, and optional chunk sizing; each request is capped at 250 chunks. `group_id` must identify related sources (for example repository, author, or assignment) so the training script can keep that group out of both sides of a validation split. The endpoint returns chunk IDs, line ranges, context, and model outputs; **no target label is inferred or assigned**. Use `GET /v1/review-queue` and `GET /v1/review-samples/{sample_id}` to retrieve pending work. Submit a review with `POST /v1/review-chunks/{chunk_id}/labels`, supplying a label, its provenance (`verified_provenance`, `author_attestation`, `reviewer_inference`, or `teacher_pseudolabel`), confidence, reviewer ID, and optional note. A `verified_provenance` label also requires an evidence reference.

The review database stores source code and is excluded from Git along with all of `.research/`. Do not enable capture on a public or untrusted network. A model score, reviewer guess, or teacher pseudo-label is not ground truth. Only binary `human_authored`/`ai_generated` labels marked `verified_provenance` or `author_attestation` with confidence at least 0.90 are considered eligible for supervised training; `verified_provenance` requires an evidence reference. Eligibility is not a claim that the labels are correct.

## Optional task-specific LoRA adapters

The tracked `train_lora.py` and `requirements-lora.txt` support separate `clox` and `mod-clox` adapters. Training refuses to proceed unless the review database contains eligible labels from at least five distinct groups per class for the selected task, and it uses a group-disjoint holdout. Teacher model scores are inputs/features only; they are never training targets. If the verified-label minimum is not met, **do not train**—collect provenance-backed labels first.

```bash
pip install -r requirements-lora.txt
python train_lora.py \
  --model mod-clox \
  --database .research/review.sqlite3
python train_lora.py \
  --model clox \
  --database .research/review.sqlite3
CLOX_LORA_ADAPTER=.research/adapters/clox-lora \
MOD_CLOX_LORA_ADAPTER=.research/adapters/mod-clox-lora \
  uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For `mod-clox`, select the adapter explicitly with `"strategy": "lora_adapted"` or compare it using `"strategy": "all"`. `clox` returns its adapter score beside the base score for each file and as a project aggregate. Adapter scores remain uncalibrated; a small validation split is not evidence of deployment reliability. The adapters, review DB, and training reports remain local and ignored by Git.

## Tests

```bash
python -m unittest discover -s tests -v
```

The local `.research/` archive contains the model card, analysis documents (including the transform-first evidence correction), research scripts, input datasets, benchmark outputs, review database, training reports, and adapter artifacts. It is intentionally excluded from Git.
