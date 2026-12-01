#!/usr/bin/env bash
# Run inside the cluster's permitted compute allocation, not a login-node training job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
METADATA_ROOT="${METADATA_ROOT:?Set METADATA_ROOT to the supplied metadata_v2 directory}"
IMAGE_ROOT="${IMAGE_ROOT:-/data/gykwak03/AIBL}"
CHECKPOINT="${CHECKPOINT:-/data/gykwak03/models/neuro-jepa-base}"
RUN_DIR="${RUN_DIR:-runs/aibl_neurojepa_clef_v1}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
LABELS="data/typed_v1/AIBL.jsonl"
FEATURES="features/aibl_neurojepa_base"
SCHEMA="features/aibl_schema_minilm.pt"
if [[ ! -f "$LABELS" ]]; then
  "$PYTHON" generate_cohorts.py --metadata-root "$METADATA_ROOT" --output data/typed_v1 --cohorts AIBL
fi
"$PYTHON" run_aibl.py inspect --labels "$LABELS"
if [[ ! -f data/aibl_volumes.csv ]]; then
  "$PYTHON" prepare_aibl_manifest.py --labels "$LABELS" --image-root "$IMAGE_ROOT" --output data/aibl_volumes.csv
fi
"$PYTHON" extract_tokens.py --manifest data/aibl_volumes.csv --checkpoint "$CHECKPOINT" --output "$FEATURES" --resume --device "$DEVICE"
if [[ ! -f "$SCHEMA" ]]; then
  "$PYTHON" schema_text.py --output "$SCHEMA"
fi
"$PYTHON" run_aibl.py fit --labels "$LABELS" --features "$FEATURES" --schema-embeddings "$SCHEMA" --output "$RUN_DIR" --device "$DEVICE"
"$PYTHON" predict_aibl.py --head "$RUN_DIR/decision_head.pt" --checkpoint "$CHECKPOINT" \
  --manifest data/aibl_volumes.csv --output "$RUN_DIR/inference_benchmark.jsonl" --limit 10 --device "$DEVICE"
