# Clox API

FastAPI service exposing only model parameters and source analysis:

- `GET /api/v1/models`
- `POST /api/v1/analyze`

Runtime options are query parameters; source code is sent in the request body. The API does not expose benchmark datasets or research reports. It does not execute submitted code.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Discover parameters

```bash
curl 'http://127.0.0.1:8000/api/v1/models'
curl 'http://127.0.0.1:8000/api/v1/models?model=mod-clox'
```

The models response lists model IDs, purposes, accepted query parameters, and body shape only.

## Analyze a short program

```bash
curl -X POST \
  'http://127.0.0.1:8000/api/v1/analyze?model=mod-clox&threshold=0.5&strategy=all&task_family=dsa' \
  -H 'Content-Type: application/json' \
  -d '{"code":"def solve():\n    print(sum(map(int, input().split())))"}'
```

## Analyze project files

```bash
curl -X POST \
  'http://127.0.0.1:8000/api/v1/analyze?model=clox&threshold=0.5' \
  -H 'Content-Type: application/json' \
  -d '{"files":[{"path":"src/main.py","code":"def main():\n    return 1"}]}'
```

Supported query parameters:

| Parameter | Applies to | Required | Values |
|---|---|---:|---|
| `model` | all | yes | `clox`, `mod-clox` |
| `threshold` | all | yes | number from `0` to `1` |
| `strategy` | `mod-clox` | no | `all`, `format_char_lr`, `pure_stylo_lr`, `char_stylo_mean` |
| `task_family` | `mod-clox` | no | free-form task label |

`clox` accepts one `code` string or a `files` array. `mod-clox` accepts one `code` string. Analysis values are uncalibrated model scores, not verified probabilities of authorship.

## Tests

```bash
python -m unittest discover -s tests -v
```

Research data, benchmarks, and prior experiments are archived locally in the gitignored `.research/` directory.
