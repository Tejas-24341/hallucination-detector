#!/usr/bin/env python3
"""Combine metrics_api.csv from results/* into one ablation table."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_CSV = RESULTS / "ablation_summary.csv"

METRIC_COLS = ["Precision", "Recall", "F1", "AUROC"]


def read_metrics(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return rows[0]


def main() -> None:
    rows = []
    for variant_dir in sorted(RESULTS.iterdir()) if RESULTS.exists() else []:
        if not variant_dir.is_dir():
            continue
        metrics_path = variant_dir / "metrics_api.csv"
        if not metrics_path.exists():
            continue
        metrics = read_metrics(metrics_path)
        row = {"variant": variant_dir.name}
        for col in METRIC_COLS:
            row[col] = metrics.get(col, metrics.get(col.lower(), ""))
        rows.append(row)

    if not rows:
        print("No metrics_api.csv files found under results/*/")
        return

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", *METRIC_COLS])
        writer.writeheader()
        writer.writerows(rows)

    header = "| Variant | " + " | ".join(METRIC_COLS) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(METRIC_COLS)) + " |"
    print(header)
    print(sep)
    for row in rows:
        print(
            "| "
            + row["variant"]
            + " | "
            + " | ".join(str(row[c]) for c in METRIC_COLS)
            + " |"
        )
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
