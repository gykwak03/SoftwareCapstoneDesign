#!/usr/bin/env bash
# Submit the paired Standard CLEF learning-rate comparison on cached PPMI tokens.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${AIBL_WORK_DIR:-$(dirname "$PROJECT")}"
export PPMI_PYTHON="${PYTHON:-$WORK/.venv/bin/python}"
export PPMI_LABELS="${PPMI_LABELS:-data/typed_v1/PPMI.jsonl}"
export PPMI_FEATURES="${PPMI_FEATURES:-features/ppmi_neurojepa_base}"
export PPMI_SCHEMA="${PPMI_SCHEMA:-features/ppmi_schema_minilm.pt}"
cd "$PROJECT"

"$PPMI_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

for name in ("PPMI_LABELS", "PPMI_SCHEMA"):
    path = Path(os.environ[name])
    if not path.is_file():
        raise SystemExit(f"Missing {name}: {path}")
manifest = Path(os.environ["PPMI_FEATURES"]) / "feature_manifest.json"
if not manifest.is_file():
    raise SystemExit(f"Missing PPMI Neuro-JEPA token manifest: {manifest}")
data = json.loads(manifest.read_text(encoding="utf-8"))
if data.get("finalized") is not True or data.get("encoder_kind") != "neuro-jepa":
    raise SystemExit("Finish extracting the PPMI Neuro-JEPA tokens before training")
PY

for arm in constant warmcos; do
  if [[ "$arm" == constant ]]; then
    lr=1e-4; schedule=constant; warmup=0
  else
    lr=5e-5; schedule=warmup-cosine; warmup=0.1
  fi
  for seed in 17 23 31; do
    name="ppmi-lr-$arm-$seed"
    run="runs/ppmi_standard_${arm}_split17_train$seed"
    if [[ -e "$run" ]] || [[ -n $(squeue -h -u "$USER" -n "$name") ]]; then
      printf 'Skipping %s (existing output or active job)\n' "$name" >&2
      continue
    fi
    PPMI_RUN_DIR="$run" PPMI_TRAIN_SEED="$seed" PPMI_LR="$lr" PPMI_LR_SCHEDULE="$schedule" PPMI_WARMUP="$warmup" \
      sbatch --parsable --job-name="$name" --partition="${AIBL_PARTITION:-batch_ugrad_advisor_x}" \
      --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task="${AIBL_CPUS:-4}" \
      --mem="${AIBL_MEMORY:-24G}" --time="${AIBL_TIME:-1-00:00:00}" \
      --chdir="$PROJECT" --output="$WORK/ppmi-$arm-$seed-%j.log" --export=ALL \
      --wrap='exec "$PPMI_PYTHON" -u run_aibl.py fit --cohort PPMI --labels "$PPMI_LABELS" --features "$PPMI_FEATURES" --schema-embeddings "$PPMI_SCHEMA" --output "$PPMI_RUN_DIR" --device cuda --head clef --preset standard --objective joint --seed 17 --train-seed "$PPMI_TRAIN_SEED" --epochs 25 --batch-size 4 --diagnosis-weighting balanced --select-by diagnosis-balanced-accuracy --learning-rate "$PPMI_LR" --lr-schedule "$PPMI_LR_SCHEDULE" --warmup-ratio "$PPMI_WARMUP" --patience 0'
  done
done
