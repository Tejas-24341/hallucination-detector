<<<<<<< HEAD
# Hallucination Detection & Grounding System

A full-stack system that detects hallucinations in LLM-generated text by grounding each claim against a source document using semantic retrieval, natural language inference (NLI), and optional Gemini-powered correction.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FRONTEND (React)                                │
│  SourceInput │ LLMInput │ SentenceAnnotation │ TrustScore │ DiffView      │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ POST /analyze (NDJSON stream)
                                   │ POST /analyze-pdf
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           BACKEND (FastAPI)                                  │
│                                                                              │
│  llm_output ──► sentence_splitter (spaCy) ──► [claim sentences]             │
│                                                                              │
│  source_text ──► chunk_document ──► embed (MiniLM) ──► FAISS index          │
│                                                                              │
│  For each sentence:                                                          │
│    retrieve_top_k (FAISS) ──► classify (NLI DeBERTa) ──► risk_score         │
│         │                                                                    │
│         └── HALLUCINATED / UNSUPPORTED ──► correct (Gemini) + NLI verify    │
│                                                                              │
│  ──► stream per-sentence JSON + overall_trust_score                         │
└─────────────────────────────────────────────────────────────────────────────┘

Verdict mapping:
  ENTAILMENT     → GROUNDED
  CONTRADICTION  → HALLUCINATED
  NEUTRAL        → UNSUPPORTED
```

## Project Structure

```
hallucination-detector/
├── backend/          # FastAPI + ML pipeline
├── frontend/         # React (Vite + Tailwind)
├── eval/             # API evaluation & ablation scripts
├── data/             # Benchmark examples (HaluEval-style)
├── docker-compose.yml
├── Dockerfile        # Backend image (CPU PyTorch + requirements)
├── .env.example
└── .env              # Local secrets (not committed)
```

## Prerequisites

- Python 3.11+
- Node.js 18+
- [Gemini API key](https://aistudio.google.com/app/apikey) (for rewriting hallucinated claims; detection-only mode works without it)

## Environment variables

Copy `.env.example` to `.env` and edit:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Required to correct non-grounded claims with Gemini |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model name |
| `NLI_POOLING` | `top1` | `top1` or `maxk` (optional ablation) |
| `RISK_MODE` | `v2` | `v2` (default) or `original` |
| `NLI_TEMPERATURE` | `1.0` | Divides NLI logits before softmax; for calibration experiments |
| `NLI_TAU_ENTAIL` | — | Optional entailment probability threshold |
| `NLI_TAU_CONTRADICT` | — | Optional contradiction probability threshold |
| `VERIFY_REQUIRES_GROUNDED` | `false` | Accept rewrites only when re-NLI is GROUNDED |
| `KEEP_SHORT_FACTUAL` | `false` | Keep short sentences with digits or mid-sentence capitals |

Per-request overrides: send a `config` object on `POST /analyze` (same field names, including NLI probability thresholds). Response includes `config_used` and `settings_used`.

## Setup

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest, httpx
python -m spacy download en_core_web_sm
```

First run downloads HuggingFace models (`all-MiniLM-L6-v2`, `nli-deberta-v3-small`) automatically.

### 2. Frontend

```bash
cd frontend
npm ci
```

## Run Locally

**Terminal 1 — Backend:**

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Frontend:**

```bash
cd frontend
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Paste source text and LLM output, then click **Analyze**. Results stream in sentence-by-sentence. Use **Detection only (no rewrite)** to skip Gemini (NLI verdicts only).

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/analyze` | JSON body — NDJSON stream by default |
| POST | `/analyze-pdf` | Multipart: `pdf_file`, `llm_output`, optional `stream`, `rewrite` |
| POST | `/extract-pdf` | Extract text from PDF only |
| GET | `/health` | Health check |

**Request fields (`POST /analyze`):**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `llm_output` | string | required | Text to verify |
| `source_text` | string | required | Ground-truth source |
| `source_documents` | array | optional | `{label, text}` for multi-doc |
| `stream` | bool | `true` | NDJSON stream vs single JSON |
| `rewrite` | bool | `true` | Gemini rewrite + verify when false skips all Gemini calls |
| `config` | object | optional | Override `nli_pooling`, `risk_mode`, `nli_temperature`, `nli_tau_entail`, `nli_tau_contradict`, and other pipeline settings |

**Response fields (non-streaming and summary event):**

| Field | Description |
|-------|-------------|
| `sentences` | Per-sentence results |
| `overall_trust_score` | `1 - mean(risk_score)` after rewrite |
| `original_trust_score` | `1 - mean(original_risk_score)` before rewrite |
| `hallucinated_count`, `grounded_count`, `unsupported_count`, `total` | Counts |
| `corrected_output` | Corrected sentences joined in order; removed and failed corrections are omitted |
| `removed_count` | Number of sentences marked `removed_not_in_source` |
| `config_used` | Effective pipeline config |
| `settings_used` | Effective risk mode, pooling, temperature, thresholds, and rewrite setting |

`original_trust_score` is deterministic and independent of rewriting. The UI labels it **Trust score (original answer)** and displays `overall_trust_score` separately as **After correction**. The default `v2` risk formula assigns contradiction risk `0.6 + 0.4 * confidence`, neutral risk `0.35 + 0.30 * (1 - retrieval_similarity)`, and entailment risk `0.5 * (1 - confidence)`, clipped to `[0, 1]`.

**Per-sentence fields** (existing fields unchanged; additions):

| Field | Description |
|-------|-------------|
| `verdict`, `risk_score`, … | Post-rewrite state (same as before) |
| `original_verdict` | NLI verdict before rewrite |
| `original_risk_score` | Risk before rewrite |
| `nli_probs` | Entailment, neutral, and contradiction probabilities |
| `evidence_relation` | `supports`, `contradicts`, or `not_mentioned`, based on the original verdict |
| `retrieval_similarity` | Cosine similarity for the top retrieved passage |
| `evidence_sentence` | Most claim-similar sentence in the displayed evidence passage |
| `correction_status` | `not_needed`, `detection_only`, `corrected`, `removed_not_in_source`, or `error` |
| `corrected_text` | NLI-verified corrected sentence, or `null` |
| `correction_error` | Error detail when correction could not be completed |
| `final_text` | Original grounded/detection-only sentence, verified correction, or `[NOT IN SOURCE]` |

**Non-streaming example:**

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"llm_output":"Your claims here.","source_text":"Source doc.","stream":false,"rewrite":false}'
```

**Detection-only with config override:**

```json
{
  "llm_output": "...",
  "source_text": "...",
  "stream": false,
  "rewrite": false,
  "config": { "nli_pooling": "maxk", "risk_mode": "v2" }
}
```

`GET /health` returns `{"status":"ok","gemini_configured":bool,"gemini_model":str}`. In rewrite mode, non-grounded sentences are corrected using up to three retrieved passages and every proposed correction is rechecked by NLI. Unverified or unavailable corrections are marked as removed or as an explicit correction error; the original false claim is never presented as corrected text.

## Docker

```bash
docker-compose up --build
```

- Backend: [http://localhost:8000](http://localhost:8000) (healthcheck waits for models; HuggingFace cache persisted in `hf_cache` volume)
- Frontend: [http://localhost:3000](http://localhost:3000) (starts after backend is healthy)

Ensure `.env` contains a valid `GEMINI_API_KEY` for rewrite mode.

## Tests

From `backend/` with the venv active:

```bash
pytest
```

Tests mock ML models and network (no real weights or Gemini calls).

## Evaluation & ablations

See [eval/README.md](eval/README.md). Quick start (backend must be running):

```bash
pip install -r eval/requirements.txt
./eval/run_ablation.sh --n 20 --seed 42
# Windows: .\eval\run_ablation.ps1 -N 20 -Seed 42
python eval/make_ablation_table.py
```

## Testing with benchmark data

Example pairs live in `data/benchmark_examples.json`. Each entry has `source`, `llm_output`, and `notes`.

**Manual UI test:** Copy `source` into the source panel and `llm_output` into the LLM panel, then analyze.

**API test with Python:**

```python
import json
import requests

with open("data/benchmark_examples.json") as f:
    examples = json.load(f)

for ex in examples:
    r = requests.post(
        "http://localhost:8000/analyze",
        json={
            "llm_output": ex["llm_output"],
            "source_text": ex["source"],
            "stream": False,
            "rewrite": False,
        },
        timeout=300,
    )
    data = r.json()
    print(f"\n=== {ex['id']} ===")
    print(f"Trust: {data['overall_trust_score']:.0%} (original: {data.get('original_trust_score', 'n/a')})")
    print(f"Grounded: {data['grounded_count']} | Hallucinated: {data['hallucinated_count']}")
    for s in data["sentences"]:
        print(f"  [{s['verdict']}] {s['text'][:80]}...")
```

For full [HaluEval](https://github.com/RUCAIBox/HaluEval) evaluation, extend `eval/evaluate_api.py` or batch through `run_pipeline()` in `pipeline.py`.

## How It Works

1. **Sentence splitting** — spaCy splits LLM output; by default drops sentences under 5 words (optional `keep_short_factual`).
2. **Retrieval** — Source is chunked (200 words, 50 overlap), embedded with `all-MiniLM-L6-v2`, indexed in FAISS; top-3 chunks retrieved per claim.
3. **NLI** — `cross-encoder/nli-deberta-v3-base` scores entailment / contradiction / neutral vs best chunk (`top1`) or pooled over top-3 (`maxk`). The larger base model improves classification quality at the cost of additional memory and inference time.
4. **Risk score** — Combines NLI confidence and retrieval similarity (`original` or `v2` formula).
5. **Rewrite & verify** — When `rewrite` is true, hallucinated claims are rewritten via Gemini (temperature 0.1) and re-checked up to 3 iterations.
6. **Trust score** — `1 - mean(risk_scores)` across all sentences; `original_trust_score` uses pre-rewrite risks.

## Troubleshooting

| Issue | What to do |
|-------|------------|
| Backend slow on first request | Models load on startup; Docker healthcheck allows ~3 minutes (`start_period`). |
| `/health` hangs during analyze | Non-streaming `/analyze` and `/analyze-pdf` run the pipeline in a thread pool so health stays responsive. |
| Rewrite always `[NOT IN SOURCE]` | Set `GEMINI_API_KEY` in `.env`. Check backend logs for `GEMINI_API_KEY is not set` or `Gemini rewrite failed` (model name, quota, API errors). |
| Wrong Gemini model | Set `GEMINI_MODEL` (default `gemini-3.8-flash`). |
| Frontend cannot reach API | Set `VITE_API_URL` (Docker: `http://localhost:8000`; dev proxy may use `/api`). |
| Deprecated SDK notice | This project uses the `google-generativeai` Python package; if Google deprecates it, migrate when ready — behaviour is unchanged until you switch SDKs. |

## License

MIT — use and modify freely.
=======
# hallucination-detector
>>>>>>> 62d6e5ebf9ecae9e84d5811ca1d956ccb7f21080
