#!/usr/bin/env python3
"""Evaluate the running hallucination API on local benchmark examples."""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import requests
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "data" / "benchmark_examples.json"
DEFAULT_API = "http://127.0.0.1:8000/analyze"


def _expected_has_hallucination(notes: str) -> bool:
    text = (notes or "").upper()
    return "HALLUCINATED" in text or "CONTRADICT" in text


def _predict_has_hallucination(api_payload: dict) -> bool:
    for sent in api_payload.get("sentences", []):
        verdict = sent.get("original_verdict") or sent.get("verdict")
        if verdict == "HALLUCINATED":
            return True
    return False


def _risk_score(api_payload: dict) -> float:
    scores = [s.get("original_risk_score", s.get("risk_score", 0.0)) for s in api_payload.get("sentences", [])]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def load_examples(n: int, seed: int) -> list[dict]:
    with BENCHMARK_PATH.open(encoding="utf-8") as f:
        rows = json.load(f)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[: min(n, len(rows))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate /analyze against benchmark examples.")
    parser.add_argument("--n", type=int, default=20, help="Number of examples to run")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--api-url", default=DEFAULT_API, help="POST /analyze URL")
    parser.add_argument(
        "--pooling",
        choices=("top1", "maxk"),
        default=None,
        help="If set, send config.nli_pooling in the request body",
    )
    parser.add_argument(
        "--risk",
        choices=("original", "v2"),
        default=None,
        help="If set, send config.risk_mode in the request body",
    )
    args = parser.parse_args()

    examples = load_examples(args.n, args.seed)
    if not examples:
        raise SystemExit(f"No examples found in {BENCHMARK_PATH}")

    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []

    for ex in examples:
        body: dict = {
            "llm_output": ex["llm_output"],
            "source_text": ex["source"],
            "stream": False,
            "rewrite": False,
        }
        config: dict = {}
        if args.pooling is not None:
            config["nli_pooling"] = args.pooling
        if args.risk is not None:
            config["risk_mode"] = args.risk
        if config:
            body["config"] = config

        response = requests.post(args.api_url, json=body, timeout=600)
        response.raise_for_status()
        data = response.json()

        y_true.append(1 if _expected_has_hallucination(ex.get("notes", "")) else 0)
        y_pred.append(1 if _predict_has_hallucination(data) else 0)
        y_score.append(_risk_score(data))

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan")
    except ValueError:
        auroc = float("nan")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag_parts = []
    if args.pooling:
        tag_parts.append(f"p{args.pooling}")
    if args.risk:
        tag_parts.append(f"r{args.risk}")
    tag = "_".join(tag_parts) if tag_parts else "run"
    out_dir = ROOT / "results" / f"{tag}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics_api.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Precision", "Recall", "F1", "AUROC", "Accuracy", "n", "seed"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
                "AUROC": round(auroc, 4) if auroc == auroc else "",
                "Accuracy": round(accuracy_score(y_true, y_pred), 4),
                "n": len(examples),
                "seed": args.seed,
            }
        )

    print(f"Wrote {metrics_path} (n={len(examples)}, accuracy={accuracy_score(y_true, y_pred):.3f})")


if __name__ == "__main__":
    main()
