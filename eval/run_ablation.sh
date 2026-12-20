#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

N=20
SEED=42
while [[ $# -gt 0 ]]; do
  case "$1" in
    --n) N="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

run_variant() {
  local name="$1"
  shift
  echo "=== $name ==="
  python eval/evaluate_api.py --n "$N" --seed "$SEED" "$@"
  latest="$(ls -td results/*/ 2>/dev/null | head -1 || true)"
  if [[ -z "$latest" ]]; then
    echo "No results folder found after $name"
    exit 1
  fi
  dest="results/${name}"
  rm -rf "$dest"
  mkdir -p "$dest"
  cp -r "${latest%/}/." "$dest/"
}

run_variant baseline
run_variant top1_original --pooling top1 --risk original
run_variant maxk_original --pooling maxk --risk original
run_variant top1_v2 --pooling top1 --risk v2
run_variant maxk_v2 --pooling maxk --risk v2

python eval/make_ablation_table.py
