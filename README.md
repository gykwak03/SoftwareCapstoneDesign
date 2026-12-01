# Neuro-JEPA + CLEF JointSchemaHead: AIBL evaluation and eleven-cohort questions

The question generator covers all eleven metadata cohorts. The first MRI model
experiment uses AIBL. The implementation follows the professor's A1/A2 answers:
cohort-specific diagnostic choices, five sampled FOMO choices (one answer plus four
random distractors), and common assessment questions without diagnosis-based routing.

## AIBL questions and labels

Every AIBL scan has the same five questions, including controls:

| ID | Type | Answers |
| --- | --- | --- |
| condition_present | noul | True / False: documented MCI or Alzheimer's disease |
| diagnosis | choice | CN / MCI / AD only |
| cdr | score | 0 / 0.5 / 1 / 2 or greater |
| delayed_recall | score | LDELTOTAL >=10 / 5-9 / 0-4 |
| mmse | score | MMSCORE 28-30 / 24-27 / 18-23 / below 18 |

`noul` is CLEF's boolean question type. JSON `null` means the answer is unobserved;
it does not mean a negative answer or a numerical zero. Choice targets are stable
semantic IDs. Score targets are zero-based **ordered tier indices**, with the raw
clinical value and source retained separately. `CDR=2` and `CDR=3` share the last
tier; their original values remain in provenance.

CN remains a diagnosis answer. A control's observed CDR, delayed recall and MMSE
are retained, including CN with CDR 0.5. Scores are validated independently even
when the diagnosis is unknown. AIBL assessment tables join by RID + VISCODE, and
each assessment separately requires a valid examination date within 90 days of
MRI (inclusive). `--max-gap-days` explicitly changes this policy. Negative missing
codes and invalid values are masked, never replaced by zero. This is a clinical
classification task, not an MRI lesion-presence annotation.

The old `aibl-three-stage-v12` JSONL is incompatible and deliberately rejected.
Regenerate rather than relabeling an old file's version string. The current
version is `aibl-multi-question-v1`.

## Environment

Use Python 3.11+ in a project environment. Install the cluster's appropriate
CUDA-enabled PyTorch build before these dependencies. CPU PyTorch is sufficient
for tests, but not the recommended full MRI experiment.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/NYUMedML/Neuro-JEPA.git third_party/Neuro-JEPA
git -C third_party/Neuro-JEPA checkout 2df20d3e0c441d5b591910dac112ddb788dc276b
python -m pip install --no-deps -e third_party/Neuro-JEPA
```

`--no-deps` uses the inference dependencies above instead of replacing the cluster's
PyTorch with upstream's training-environment pins. The official code must include
`load_backbone_from_hf`, which supports a local config + safetensors directory.
Keep the upstream source checkout pinned for an experiment (`git rev-parse HEAD`).
NIfTI reading uses MONAI/nibabel. DICOM inputs additionally require `dcm2niix` on PATH.

The downloaded checkpoint is used directly from:

```text
/data/gykwak03/models/neuro-jepa-base/config.json
/data/gykwak03/models/neuro-jepa-base/model.safetensors
```

No TorchScript conversion and no second weight download are required.

## Generate questions for all cohorts

```bash
python generate_cohorts.py --metadata-root /path/to/metadata_v2 --output data/typed_v1
python validate_outputs.py data/typed_v1
```

Select a subset using `--cohorts AIBL COBRE`, or make the FOMO T1w subset in a
**different output directory** using `--cohorts FOMO300K --fomo-images t1w`.
The complete FOMO file and T1w subset overlap and must not be concatenated.
Outputs are exclusive: existing files are not overwritten. Each output has a
summary with row count, within-cohort subject count, observed labels and SHA256.

| Cohort | Questions beyond documented condition/group |
| --- | --- |
| AIBL | CDR, delayed recall, MMSE; common across CN/MCI/AD |
| ADNI | Diagnosis only; no invented CDR or protein biomarker labels |
| FOMO300K | Five diagnostic options, explicit dementia category and WHO grade when recorded |
| NYUMets | Primary cancer, matched initial metastasis count; no inferred MRI tumor volume |
| PPMI | Recorded GDS-15 depressive symptom score, not Parkinson motor severity |
| CANDI | Four documented groups, including bipolar psychosis subgroups; no fabricated severity |
| CCNMD | Separate sibling groups; individually validated SAPS/SANS items |
| COBRE | PANSS total and subscales; conflicting repeated assessments are masked |
| DecNef | README diagnosis codes, PANSS and BDI-II joined from the supplementary tables |
| MCICShare | Recorded symptom composites with numeric values retained; no invented severity thresholds |
| NUSDAST | Four documented groups including siblings; no fabricated symptom scores |

FOMO sampling uses original fine diagnostic labels, not the ten plotting categories.
Sampling/shuffling is reproducible per record and seed. Unknown diagnosis stays
unknown and is never inserted as an answer. Boolean and ordered score criteria
are not shuffled. FOMO's grade-related diagnosis can already contain the same
information as its grade question; metadata marks these labels as non-independent.

Additional cohorts are subject/visit metadata records until matched to an actual
image manifest. In particular MCICShare has 213 metadata subjects, while the PDF
reports 212 locally imaged subjects. Do not call these output counts verified MRI
sample counts. CCNMD SAPS/SANS item values must be integer 0-5; outliers, fractions
and missing codes are masked. PANSS total/positive/negative/general ranges are
30-210 / 7-49 / 7-49 / 16-112. Supplementary or repeated conflicting values are
masked instead of selecting the first row. Sibling status is retained as a study
group and does not automatically become a healthy or diseased boolean answer.
Cross-cohort overlap still requires original-ID and image-inventory reconciliation
before any future combined training; the current model experiment is AIBL-only.

The supplied metadata_v2 omits the older SOOP acute-stroke confirmation table.
Those unconfirmed rows remain unobserved rather than being labeled as stroke or
control. Supply a separately verified table using `--soop-labels /path/to/table.tsv`
when available; the source and rule are retained in each record.

`scripts/_legacy_*` are internal, reviewed ID-joining adapters for the original
cohorts. Their old shared requests are replaced by the typed cohort-specific
requests in the public `generate_cohorts.py` entry point.

## Prepare AIBL images and Neuro-JEPA tokens

```bash
python run_aibl.py inspect --labels data/typed_v1/AIBL.jsonl
python prepare_aibl_manifest.py --labels data/typed_v1/AIBL.jsonl \
  --image-root /data/gykwak03/AIBL --output data/aibl_volumes.csv
python extract_tokens.py --manifest data/aibl_volumes.csv \
  --checkpoint /data/gykwak03/models/neuro-jepa-base \
  --output features/aibl_neurojepa_base
```

The manifest has exactly `image_id,path`. Paths can be NIfTI volumes or single-series
DICOM folders. Automatic discovery rejects ambiguous matches and missing images;
resolve these using an explicit manifest. A DICOM directory must identify one
3D series. If dcm2niix reports uneven slice spacing and emits both that series
and its equal-spacing `_Eq` copy, extraction and inference use the corrected
volume. The cache records `dicom_spacing_equalized` for those images. Distinct
series still fail with the image ID and output filenames. MRI geometry must be
preserved in NIfTI; arbitrary `.npy`
volumes without an affine are not silently accepted.

The extractor calls the official strict local loader, freezes the encoder and
uses official `loading_transforms` + `vit3d_transforms(mode='test')`. This includes
RAS orientation, 1 mm resampling, intensity scaling, foreground handling and the
configured spatial shape. It does not add a separate MNI registration step.
The tuple `(feature_tokens, moe_scores)` is handled and **spatial tokens** are
saved, not a pooled vector. The cache records config/checkpoint hashes, preprocessing
identity, per-array hashes, token shape and encoder time. `--resume` verifies existing
arrays and accepts only identical extraction provenance. The training runner checks
the completed cache and each selected token file's fingerprint.

Use `--4` (or `--gpus 4`) with `extract_tokens.py` to assign independent scans to
four visible CUDA devices on the same node. One process owns each GPU, and the
parent publishes each successful result to the same feature cache. The GPU count
does not change the cache fingerprint. An interrupted single-GPU extraction can
therefore continue with four GPUs using `--resume` and the original checkpoint,
manifest, storage dtype, environment and output directory. A single untracked
file left by the old extractor is backed up and recomputed if its ID belongs to
the original manifest. Completed arrays still require recorded source and token
checksums before they are reused.

## Encode schema text and train the head

```bash
python schema_text.py --output features/aibl_schema_minilm.pt
python run_aibl.py fit --labels data/typed_v1/AIBL.jsonl \
  --features features/aibl_neurojepa_base \
  --schema-embeddings features/aibl_schema_minilm.pt \
  --output runs/aibl_neurojepa_clef_v1 --device auto
```

Question/option representations use a separately frozen MiniLM text encoder,
downloaded once or supplied as a local directory via `--text-model`. Only schema
text is encoded; patient identifiers and clinical answers are not input. The
current benchmark is image-only and does not consume age, sex or APOE. These fields
are not silently mixed into the image baseline.

The head preserves CLEF's option Evidence Routing, weighted question summaries,
question-type embeddings, joint Transformer Decoder and option scoring. Neuro-JEPA
tokens replace LLM memory and MiniLM representations replace LLM text states.
This is an **MRI adaptation of the architecture**, not direct reuse of CLEF's
Qwen backbone or pretrained head weights. See [source attribution](THIRD_PARTY.md).

New heads use CLEF's sigmoid gate over the sum of scaled cosine and residual
scores. The selected scoring mode is stored in the checkpoint and metrics.
Existing head checkpoints with no recorded mode are loaded with the earlier
residual-only tanh gate and retain their original predictions. To evaluate the
sigmoid gate, use the existing feature and schema caches and fit a new head in a
new run directory. Keep the same labels and seed to reproduce the patient split.
On Moana, submit just head training with `bash scripts/submit_seraph.sh --head-only`
after the token cache is finalized and the schema cache is available.

Defaults retain width 1024, routing 2, decoder 4, attention heads 16 and FFN 4096.
Batch size defaults to 4. Explicit dimension overrides are recorded in the run.
Actual VRAM and throughput on A2000 12 GB / RTX 3090 must be measured on the server.
The text encoder is absent from the training graph after its embeddings are cached.
The default MRI-adapted head has about 99.7 million trainable parameters; it is
not a reduced-width variant. Cached frozen image tokens avoid storing encoder
activations during head training.

All five answers are computed jointly in one forward call. Each question has an
independently masked loss and Softmax. No diagnosis is supplied to select a CDR
branch. Choice-option permutations are restored to semantic IDs and tested for
equivariance; score order stays fixed. Patient-level 70/15/15 splits keep all visits
together. The validation set selects the checkpoint and fits a temperature for
each question; test labels are not used to tune either.

The report includes each question's support, AUROC, ECE, Brier score, F1, confusion
matrix, and ordered-tier error for score questions. Undefined AUROC classes are
reported as null. The fully observed five-answer accuracy and condition/diagnosis
inconsistency are reported separately. CDR 2+ error is a tier-index error, not an
unjustified raw CDR estimate. Timing and peak GPU allocation for cached-token head
training are labeled separately from MRI encoding time.

Inside an allocated Seraph compute job, the same steps can be run with:

```bash
METADATA_ROOT=/path/to/metadata_v2 IMAGE_ROOT=/data/gykwak03/AIBL \
  bash scripts/run_seraph.sh
```

Choose a new `RUN_DIR` for a new experiment. Existing outputs are protected.
The script defaults to `DEVICE=cuda`, so missing GPU allocation fails clearly.
It finishes with a ten-volume runtime benchmark; those predictions are not an
additional held-out accuracy evaluation.

To submit the existing AIBL experiment from the Moana login node:

```bash
cd /data/gykwak03/capstone_mri/SoftwareCapstoneDesign
bash scripts/submit_seraph.sh --4
```

With no flag, the submission requests one GPU. `--4` requests four GPUs on one
node for extraction. If the site only offers GPUs across several nodes, use the
single-GPU mode. Inside an existing four-GPU allocation, use
`bash scripts/run_seraph.sh --4` with the usual path variables set. The head
training and inference benchmark still run on one GPU. A fresh head fit begins
if a previous job stopped during training. The extraction cache is shared across
these jobs, so stop or finish the old job before submitting another, especially
when the old job is running the previous extractor without a cache lock.

The submission script uses the sibling `.venv`, `Neuro-JEPA`, `metadata_v2` and
`AIBL/origin_v250110` paths under `capstone_mri`. You can override these with
`PYTHON`, `CHECKPOINT`, `METADATA_ROOT` and `IMAGE_ROOT`. For DICOM conversion,
install `dcm2niix` in that venv or provide it on `PATH`. The script uses the
partition `batch_ugrad_advisor_x` with Slurm's default account and QoS. Use
`AIBL_PARTITION`, `AIBL_CPUS`, `AIBL_MEMORY` or `AIBL_TIME` to override job
resources. Logs are `capstone_mri/aibl-JOBID.log` and the run output defaults to
`runs/aibl_JOBID` in the repository.

For complete MRI-to-answer inference after training:

```bash
python predict_aibl.py --head runs/aibl_neurojepa_clef_v1/decision_head.pt \
  --checkpoint /data/gykwak03/models/neuro-jepa-base \
  --manifest data/aibl_volumes.csv --output runs/aibl_predictions.jsonl --device cuda
```

This calls the frozen Neuro-JEPA encoder and joint head once per MRI and writes
five calibrated answers with per-option probabilities. It verifies the training
checkpoint/config and upstream implementation fingerprints. The runtime sidecar
separates preprocessing and encoder-plus-head time, and records combined peak
GPU allocation/reservation, GPU name and total VRAM at batch size one. Peak GPU
allocation is process tensor usage; other processes and driver overhead can
consume additional VRAM.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover normal scores, independent missingness, exact tier boundaries, 90-day
matching, schema/choice identity, FOMO distractors, participant splits, masking,
padding invariance, option permutation, inter-question interaction, backward
gradients, official loader arguments/tuple outputs, and a one-epoch synthetic-token
fit with all five metric sets. An integration test also loads a synthetic tiny
checkpoint through the official code, preprocesses a NIfTI, exports/resumes its
tokens, and runs complete MRI-to-five-answer inference. These are not tests of
the downloaded Base weights or measurements of MRI diagnostic performance.
Keep metadata, images, pretrained weights, caches and runs out of Git.
