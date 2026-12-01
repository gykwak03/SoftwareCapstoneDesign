#!/usr/bin/env bash
# Submit from the Moana login node. Four GPUs must be available on the same node.
set -euo pipefail
case "${*}" in
  "") GPUS=1; LAUNCH='exec bash scripts/run_seraph.sh' ;;
  --4) GPUS=4; LAUNCH='exec bash scripts/run_seraph.sh --4' ;;
  *) printf 'Usage: bash scripts/submit_seraph.sh [--4]\n' >&2; exit 2 ;;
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
for filename in config.json model.safetensors; do
  if [[ ! -s "$CHECKPOINT/$filename" ]]; then
    printf 'Missing Neuro-JEPA file: %s\n' "$CHECKPOINT/$filename" >&2
    exit 2
  fi
done

# Slurm runs a spooled copy of the submission script. Open the original runner
# from the repository so its BASH_SOURCE still points at the project.
sbatch --job-name=aibl-jepa --partition="${AIBL_PARTITION:-batch_ugrad_advisor_x}" \
  --nodes=1 --ntasks=1 --gres="gpu:$GPUS" --cpus-per-task="${AIBL_CPUS:-$((GPUS * 4))}" \
  --mem="${AIBL_MEMORY:-24G}" --time="${AIBL_TIME:-1-00:00:00}" \
  --chdir="$PROJECT" --output="$WORK/aibl-%j.log" --export=ALL \
  --wrap="$LAUNCH"
