#!/usr/bin/env bash
# Submit the paired Standard CLEF experiment for a typed MRI cohort.
set -euo pipefail
if (( $# != 2 )); then
  printf 'Usage: bash scripts/submit_standard.sh COHORT MRI_MANIFEST\n' >&2
  exit 2
fi

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${AIBL_WORK_DIR:-$(dirname "$PROJECT")}"
export STANDARD_COHORT="$1" STANDARD_MANIFEST="$(realpath -- "$2")"
cohort="${STANDARD_COHORT,,}"
export STANDARD_PYTHON="${PYTHON:-$WORK/.venv/bin/python}"
export STANDARD_LABELS="${STANDARD_LABELS:-data/typed_v1/$STANDARD_COHORT.jsonl}"
export STANDARD_ALLOW_MISSING="${STANDARD_ALLOW_MISSING:-0}"
export STANDARD_FEATURES="features/${cohort}_neurojepa_base"
export STANDARD_SCHEMA="features/${cohort}_schema_minilm.pt"
export STANDARD_CHECKPOINT="${CHECKPOINT:-$WORK/Neuro-JEPA}"
export PATH="$WORK/.venv/bin:$PATH"
partition="${AIBL_PARTITION:-batch_ugrad_advisor_x}"
cd "$PROJECT"
umask 077

"$STANDARD_PYTHON" - <<'PY'
import os
from pathlib import Path

from aibl_cohort import load_cohort_spec, read_scans, split_scans
from extract_tokens import read_manifest

cohort = os.environ["STANDARD_COHORT"]
labels = Path(os.environ["STANDARD_LABELS"])
spec = load_cohort_spec(cohort, labels)
scans = read_scans(labels, spec)
volumes = read_manifest(Path(os.environ["STANDARD_MANIFEST"]))
label_ids = {scan.image_id for scan in scans}
missing_ids = label_ids - volumes.keys()
if volumes.keys() - label_ids:
    raise SystemExit(f"{cohort}: manifest contains MRI IDs absent from the labels")
if missing_ids and os.environ["STANDARD_ALLOW_MISSING"] != "1":
    raise SystemExit(f"{cohort}: manifest is missing {len(missing_ids)} typed MRI labels")
expected = set(range(len(spec.option_ids["diagnosis"])))
for split, scans_in_split in split_scans(scans, 17).items():
    available = [scan for scan in scans_in_split if scan.image_id in volumes]
    if {scan.diagnosis for scan in available if scan.diagnosis >= 0} != expected:
        raise SystemExit(f"{cohort}: {split} does not cover all diagnosis classes")
    if split == "train" and any(
        not any(scan.labels[index] >= 0 for scan in available)
        for index in range(len(spec.question_ids))
    ):
        raise SystemExit(f"{cohort}: a joint question has no training labels")
print(f"{cohort}: {len(volumes)}/{len(label_ids)} MRI inputs and three participant splits verified")
PY

mkdir -p features
exec 9>"features/.${cohort}_standard.submit.lock"
flock -n 9

submit() {
  local output dependency_job="$1"
  local -a dependency
  shift
  while true; do
    dependency=()
    if [[ -n "$dependency_job" ]]; then
      local state
      state="$(sacct -n -X -j "$dependency_job" --format=State --parsable2 | head -n 1)"
      case "$state" in
        COMPLETED) ;;
        ''|PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED)
          dependency=(--dependency="afterok:$dependency_job" --kill-on-invalid-dep=yes)
          ;;
        *)
          printf 'Token preparation %s ended in %s\n' "$dependency_job" "$state" >&2
          return 1
          ;;
      esac
    fi

    local errors
    errors="$(mktemp)"
    if output="$(sbatch "${dependency[@]}" "$@" 2>"$errors")"; then
      cat "$errors" >&2
      rm -- "$errors"
      printf '%s\n' "$output"
      return
    fi
    if [[ "${STANDARD_WAIT_FOR_SLOTS:-0}" != 1 ]] || ! grep -q 'QOSMaxSubmitJobPerUserLimit' "$errors"; then
      cat "$errors" >&2
      rm -- "$errors"
      return 1
    fi
    rm -- "$errors"
    printf '%s waiting for a Slurm submission slot\n' "$STANDARD_COHORT" >&2
    sleep 45
  done
}

prep_name="$cohort-tokens"
prep_id="$(squeue -h -u "$USER" -n "$prep_name" -o '%i')"
if [[ -z "$prep_id" ]]; then
  prep_id="$(submit '' --parsable --job-name="$prep_name" --partition="$partition" \
    --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=16 \
    --mem="${AIBL_MEMORY:-24G}" --time="${AIBL_TIME:-1-00:00:00}" \
    --chdir="$PROJECT" --output="$WORK/$cohort-tokens-%j.log" --export=ALL \
    --wrap='
      set -eu
      umask 077
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
      if [ ! -s "$STANDARD_SCHEMA" ]; then
        temp_schema="$STANDARD_SCHEMA.$SLURM_JOB_ID.tmp"
        "$STANDARD_PYTHON" -u schema_text.py --cohort "$STANDARD_COHORT" --labels "$STANDARD_LABELS" --output "$temp_schema" --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
        mv -- "$temp_schema" "$STANDARD_SCHEMA"
      fi
      exec "$STANDARD_PYTHON" -u extract_tokens.py --manifest "$STANDARD_MANIFEST" --checkpoint "$STANDARD_CHECKPOINT" --output "$STANDARD_FEATURES" --device cuda --4 --resume
    ')"
  prep_id="${prep_id%%;*}"
fi
printf '%s token preparation %s\n' "$STANDARD_COHORT" "$prep_id"

for arm in constant warmcos; do
  if [[ "$arm" == constant ]]; then
    lr=1e-4
    schedule=constant
    warmup=0
  else
    lr=5e-5
    schedule=warmup-cosine
    warmup=0.1
  fi
  for seed in 17 23 31; do
    name="$cohort-lr-$arm-$seed"
    run="runs/${cohort}_standard_${arm}_split17_train$seed"
    if [[ -e "$run" ]] || [[ -n $(squeue -h -u "$USER" -n "$name") ]]; then
      printf 'Skipping %s (existing output or active job)\n' "$name" >&2
      continue
    fi
    STANDARD_RUN="$run" STANDARD_SEED="$seed" STANDARD_LR="$lr" STANDARD_SCHEDULE="$schedule" STANDARD_WARMUP="$warmup" \
      submit "$prep_id" --parsable --job-name="$name" --partition="$partition" \
      --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task="${AIBL_CPUS:-4}" \
      --mem="${AIBL_MEMORY:-24G}" --time="${AIBL_TIME:-1-00:00:00}" \
      --chdir="$PROJECT" --output="$WORK/$cohort-$arm-$seed-%j.log" --export=ALL \
      --wrap='
        umask 077
        set --
        if [ "$STANDARD_ALLOW_MISSING" = 1 ]; then
          set -- --allow-missing-features
        fi
        exec "$STANDARD_PYTHON" -u run_aibl.py fit --cohort "$STANDARD_COHORT" --labels "$STANDARD_LABELS" --features "$STANDARD_FEATURES" --schema-embeddings "$STANDARD_SCHEMA" --output "$STANDARD_RUN" --device cuda --head clef --preset standard --objective joint --seed 17 --train-seed "$STANDARD_SEED" --epochs 25 --batch-size 4 --diagnosis-weighting balanced --select-by diagnosis-balanced-accuracy --learning-rate "$STANDARD_LR" --lr-schedule "$STANDARD_SCHEDULE" --warmup-ratio "$STANDARD_WARMUP" --patience 0 "$@"
      '
  done
done
