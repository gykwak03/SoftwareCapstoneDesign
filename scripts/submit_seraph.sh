#!/usr/bin/env bash
# Submit from the Moana login node. Four GPUs must be available on the same node.
set -euo pipefail
case "${*}" in
  "") GPUS=1; LAUNCH='exec bash scripts/run_seraph.sh' ;;
  --4) GPUS=4; LAUNCH='exec bash scripts/run_seraph.sh --4' ;;
  --head-only) GPUS=1; LAUNCH='exec bash scripts/run_seraph.sh --head-only' ;;
  *) printf 'Usage: bash scripts/submit_seraph.sh [--4|--head-only]\n' >&2; exit 2 ;;
esac

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${AIBL_WORK_DIR:-$(dirname "$PROJECT")}"
export PYTHON="${PYTHON:-$WORK/.venv/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export METADATA_ROOT="${METADATA_ROOT:-$WORK/metadata_v2}"
export IMAGE_ROOT="${IMAGE_ROOT:-$WORK/AIBL/origin_v250110}"
export CHECKPOINT="${CHECKPOINT:-$WORK/Neuro-JEPA}"
export DEVICE=cuda

if [[ ! -x "$PYTHON" ]]; then
  printf 'Python is not executable: %s\n' "$PYTHON" >&2
  exit 2
fi
if [[ "$*" == --head-only ]]; then
  "$PYTHON" - "$PROJECT" "${AIBL_HEAD:-clef}" <<'PY'
import json
from pathlib import Path
import sys

project = Path(sys.argv[1])
manifest = project / "features/aibl_neurojepa_base/feature_manifest.json"
if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("finalized") is not True:
    raise SystemExit("The AIBL token cache is incomplete. Finish extraction before submitting head training.")
required = ["data/typed_v1/AIBL.jsonl"]
if sys.argv[2] == "clef":
    required.append("features/aibl_schema_minilm.pt")
for name in required:
    if not (project / name).is_file():
        raise SystemExit(f"Missing head training input: {name}")
PY
else
  for filename in config.json model.safetensors; do
    if [[ ! -s "$CHECKPOINT/$filename" ]]; then
      printf 'Missing Neuro-JEPA file: %s\n' "$CHECKPOINT/$filename" >&2
      exit 2
    fi
  done
fi

# Slurm runs a spooled copy of the submission script. Open the original runner
# from the repository so its BASH_SOURCE still points at the project.
sbatch --job-name=aibl-jepa --partition="${AIBL_PARTITION:-batch_ugrad_advisor_x}" \
  --nodes=1 --ntasks=1 --gres="gpu:$GPUS" --cpus-per-task="${AIBL_CPUS:-$((GPUS * 4))}" \
  --mem="${AIBL_MEMORY:-24G}" --time="${AIBL_TIME:-1-00:00:00}" \
  --chdir="$PROJECT" --output="$WORK/aibl-%j.log" --export=ALL \
  --wrap="$LAUNCH"
