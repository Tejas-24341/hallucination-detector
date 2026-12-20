# Evaluation & ablations

This folder holds scripts to evaluate the hallucination API against labeled data and to run pooling/risk ablations.

## Setup

```bash
cd eval
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Ensure the backend is running (`uvicorn main:app --port 8000` from `backend/`).

## Main script

`evaluate_api.py` runs `data/benchmark_examples.json` against a live `/analyze` endpoint. Extend or replace it for full HaluEval runs.

- Accepts `--n`, `--seed`, `--api-url`.
- Accept **`--pooling top1|maxk`** and **`--risk original|v2`**. When set, send them in the JSON body as:

```json
{
  "config": {
    "nli_pooling": "maxk",
    "risk_mode": "v2"
  }
}
```

- Write `metrics_api.csv` under a results subfolder with columns including Precision, Recall, F1, and AUROC.

## Ablation runner

From the repo root (with backend up):

```bash
# Linux/macOS
./eval/run_ablation.sh --n 20 --seed 42

# Windows
.\eval\run_ablation.ps1 -N 20 -Seed 42
```

Each variant is copied to `results/<variant>/` so prior runs are not overwritten.

## Combined table

```bash
python eval/make_ablation_table.py
```

Prints a Markdown table and writes `results/ablation_summary.csv`.
