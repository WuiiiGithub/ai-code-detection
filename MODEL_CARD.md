# Model Card

## Intended use

Research comparison and cautious triage of Python source code. The API provides separate `clox` and `mod-clox` outputs with explicit evidence and abstention behavior.

## Not intended for

Determining an individual's authorship, proving AI use, or making employment, educational, disciplinary, or other consequential decisions. Scores must not be used as sole evidence.

## Models and strategies

### `clox-char-format-lr-v1`

- Character TF-IDF (3-5 character n-grams, `char_wb`) plus logistic regression.
- The packaged character model was trained on 8 pre-2020 human calibration files and 8 AI-labeled calibration files from one repository.
- Input is normalized with Python AST unparsing when parseable.
- Evaluated as a file-level detector; the API's arithmetic-mean project aggregation was not separately validated.
- Repository-disjoint proxy test: 140 historical human files and 9 positive-labeled external repository files; 96.6% accuracy, 76.2% AI F1, 2.9% FPR.
- Positive labels are repository-level proxies, not verified per-file provenance.

### `mod-clox-candidate-strategies-v2`

- The API exposes three executable candidates: format-normalized character LR, pure stylometric LR, and their arithmetic mean. A request can select one or return all three.
- Requires parseable Python with at least 12 non-empty lines; otherwise returns `insufficient_evidence`.
- The character component uses the same 8-human/8-AI-labeled-file calibration artifact described above.
- Python DSA corpus: 114 human and 20 AI-labeled examples; the hybrid achieved 93.3% accuracy, 72.7% AI F1, and 0.9% FPR. Extended DSA evaluation: 114 human and 28 AI-labeled examples; hybrid achieved 90.1% accuracy, 68.2% AI F1, and 0.9% FPR.
- The corpus is small and not sufficient to establish robust transfer to new authors, tasks, schools, or AI systems.
- `/v1/models` also exposes every DSA report row above 80% accuracy. Rows without a packaged scorer are marked evaluation-only, including high direct-source-transfer results based on only 10-13 held-out AI snippets.

## Calibration and thresholds

Every `/v1/analyze` request must supply `threshold` in the range [0, 1]. It controls only the returned class label; it does not change model scores. Historical evaluations used strategy-specific thresholds (0.50 for character LR and the hybrid, 0.60 for pure stylometry). The underlying scores have not been calibrated on a representative deployment population. The `ai_probability_estimate` field is retained for API convenience but must not be interpreted as a trustworthy authorship probability. `clox` project aggregation is an arithmetic mean and is especially not a project-level posterior.

## Known limitations

- Historical and repository-proxy labels do not establish authorship for every file.
- Human copying, AI copying, shared prompts/templates, and AI-assisted edits are not reliably distinguishable from source text alone.
- The test populations are small; performance and calibration may shift substantially across task, language, author, and source.
- The character model's AST normalization removes comments, and the stylometric model has a negative comment-ratio coefficient. Verbose AI-style comments therefore are not evidence used positively by the current scores; the API exposes comment diagnostics but does not treat them as validated authorship evidence.
- Python is the supported language. Short or malformed snippets may be out of scope and result in abstention.
- A false positive can cause serious harm. Use independent evidence and human review; never make an adverse decision from this output alone.
