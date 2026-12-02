#!/usr/bin/env bash
# Run inside the cluster's permitted compute allocation, not a login-node training job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
HEAD_ONLY=false
case "${*}" in
  "") GPUS=1 ;;
  --4) GPUS=4 ;;
  --head-only) GPUS=1; HEAD_ONLY=true ;;
  *) printf 'Usage: bash scripts/run_seraph.sh [--4|--head-only]\n' >&2; exit 2 ;;
esac
IMAGE_ROOT="${IMAGE_ROOT:-/data/gykwak03/AIBL}"
CHECKPOINT="${CHECKPOINT:-/data/gykwak03/models/neuro-jepa-base}"
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  RUN_DIR="${RUN_DIR:-runs/aibl_${SLURM_JOB_ID}}"
else
  RUN_DIR="${RUN_DIR:-runs/aibl_neurojepa_clef_v1}"
fi
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
if [[ "$GPUS" == 4 ]]; then
  # Keep four independent CPU preprocessing workers within the Slurm CPU budget.
  threads=$(( ${SLURM_CPUS_PER_TASK:-4} / GPUS ))
  export OMP_NUM_THREADS=$(( threads > 0 ? threads : 1 ))
  export MKL_NUM_THREADS="$OMP_NUM_THREADS"
  export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
fi
LABELS="data/typed_v1/AIBL.jsonl"
FEATURES="features/aibl_neurojepa_base"
SCHEMA="features/aibl_schema_minilm.pt"
if [[ "$HEAD_ONLY" == true ]]; then
  HEAD="${AIBL_HEAD:-clef}"
  FIT_OPTIONS=(--head "$HEAD" --preset "${AIBL_PRESET:-standard}"
    --seed "${AIBL_SEED:-17}" --epochs "${AIBL_EPOCHS:-25}")
  if [[ "$HEAD" == clef ]]; then
    FIT_OPTIONS+=(--schema-embeddings "$SCHEMA")
  fi
  [[ -z ${AIBL_OBJECTIVE:-} ]] || FIT_OPTIONS+=(--objective "$AIBL_OBJECTIVE")
  [[ -z ${AIBL_DIAGNOSIS_WEIGHTING:-} ]] || FIT_OPTIONS+=(--diagnosis-weighting "$AIBL_DIAGNOSIS_WEIGHTING")
  [[ -z ${AIBL_SELECT_BY:-} ]] || FIT_OPTIONS+=(--select-by "$AIBL_SELECT_BY")
  [[ -z ${AIBL_TRAIN_SEED:-} ]] || FIT_OPTIONS+=(--train-seed "$AIBL_TRAIN_SEED")
  [[ -z ${AIBL_BATCH_SIZE:-} ]] || FIT_OPTIONS+=(--batch-size "$AIBL_BATCH_SIZE")
  [[ -z ${AIBL_LEARNING_RATE:-} ]] || FIT_OPTIONS+=(--learning-rate "$AIBL_LEARNING_RATE")
  [[ -z ${AIBL_PATIENCE:-} ]] || FIT_OPTIONS+=(--patience "$AIBL_PATIENCE")
  exec "$PYTHON" run_aibl.py fit --labels "$LABELS" --features "$FEATURES" \
    --output "$RUN_DIR" --device "$DEVICE" "${FIT_OPTIONS[@]}"
fi
METADATA_ROOT="${METADATA_ROOT:?Set METADATA_ROOT to the supplied metadata_v2 directory}"
if [[ ! -f "$LABELS" ]]; then
  "$PYTHON" generate_cohorts.py --metadata-root "$METADATA_ROOT" --output data/typed_v1 --cohorts AIBL
fi
"$PYTHON" run_aibl.py inspect --labels "$LABELS"
if [[ ! -f data/aibl_volumes.csv ]]; then
  "$PYTHON" prepare_aibl_manifest.py --labels "$LABELS" --image-root "$IMAGE_ROOT" --output data/aibl_volumes.csv
fi
"$PYTHON" extract_tokens.py --manifest data/aibl_volumes.csv --checkpoint "$CHECKPOINT" --output "$FEATURES" --resume --device "$DEVICE" --gpus "$GPUS"
if [[ ! -f "$SCHEMA" ]]; then
  "$PYTHON" schema_text.py --output "$SCHEMA"
fi
"$PYTHON" run_aibl.py fit --labels "$LABELS" --features "$FEATURES" --schema-embeddings "$SCHEMA" --output "$RUN_DIR" --device "$DEVICE"
"$PYTHON" predict_aibl.py --head "$RUN_DIR/decision_head.pt" --checkpoint "$CHECKPOINT" \
  --manifest data/aibl_volumes.csv --output "$RUN_DIR/inference_benchmark.jsonl" --limit 10 --device "$DEVICE"
