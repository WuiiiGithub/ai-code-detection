# AI Code Detection Research API

This repository exposes two separate Python scoring profiles:

- **`clox`**: format-normalized character n-gram logistic regression for large Python projects. It scores each file and returns the arithmetic mean across scored files.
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

Responses include `ai_probability_estimate`, `human_probability_estimate`, `prediction`, the request threshold, `calibration_status`, model-specific evidence, and candidate agreement. With `strategy: "all"`, `mod-clox` returns all available candidate scores: `format_char_lr`, `pure_stylo_lr`, and `char_stylo_mean`. It also reports comment density and the known comment handling of each feature family. If a program is too short for the stylometric model, affected strategy outputs are `insufficient_evidence`. `GET /v1/models` lists all DSA report rows above 80% accuracy and marks which have packaged inference implementations; high-scoring source-transfer rows are evaluation-only.

## Model selection and reported results

| API strategy | Reported evaluation |
|---|---|
| `clox` / format-normalized character LR | 140 historical human files + 9 external repository-level positive proxies: 96.6% accuracy, 76.2% AI F1, 2.9% FPR |
| `mod-clox` / `format_char_lr` | Python DSA corpus, 114 human + 20 AI-labeled examples: 86.6% accuracy, 43.8% AI F1, 4.4% FPR |
| `mod-clox` / `pure_stylo_lr` | Same corpus: 88.8% accuracy, 40.0% AI F1, 0% FPR; evaluated at threshold 0.60 |
| `mod-clox` / `char_stylo_mean` | Same corpus: 93.3% accuracy, 72.7% AI F1, 0.9% FPR |

These are small, source-specific research evaluations, not estimates of performance on every repository, assignment, or contemporary student population. The nine `clox` positive examples are repository-level proxies, not verified AI-written files. DSA labels also depend on corpus/source assumptions.

`mod-clox` uses the Char+Stylo result from the general Python DSA corpus rather than the higher-scoring direct ChatGPT/Gemini transfer rows: those transfer rows contain only 10-13 held-out AI snippets per direction and reuse the same historical human controls, so they are not a sound basis for a general student-program model. The shared character model was trained from only 8 pre-2020 human files and 8 AI-labeled calibration files; this is a research prototype, not a production-grade training set.

The sample verbose-comment BFS case exposed a root cause: AST formatting normalization removes comments before character-LR scoring, while the stylometric component gives comment ratio a negative coefficient (`-0.2291`). Thus verbose comments do not help the current score and can push the style score downward. The API now returns comment diagnostics and every packaged strategy separately rather than hiding this disagreement. Do not tune a threshold to one example and interpret it as validated performance.

For that exact example, the hybrid score is about `0.428`: with request threshold `0.40`, character LR and the hybrid say `AI-like` while pure stylometry says `human-like`; at the benchmark threshold `0.50`, all three say `human-like`. This is a documented false negative at the evaluated operating point, not a claim that the model now reliably detects such code.

## Probability and high-stakes limitations

The returned values are **uncalibrated model scores**, not validated probabilities that a person used AI. The `clox` multi-file value is an arithmetic mean of file scores and is not calibrated as a project-level posterior. AI assistance, human copying, shared templates, refactoring, and formatting can all produce overlapping code patterns.

Use the API for research or cautious triage only. Do not use its scores as the sole basis for employment, academic, or disciplinary decisions. Require independent evidence, human review, a meaningful appeal process, and representative validation before any consequential use.

## Tests

```bash
python -m unittest discover -s tests -v
```

The local `.research/` archive contains the full analysis documents, research scripts, input datasets, and benchmark result files. It is intentionally excluded from Git.
