# AIBL single-pass Brain FM decision evaluation

This baseline assesses a lightweight Cross-Attention Decision Head on frozen brain MRI encoder tokens. Three learned queries attend to the same tokens in one forward pass. The first decision selects control or condition present, the second selects MCI or AD on the condition branch, and the third uses the predicted diagnosis to select a Global CDR branch. The AIBL benchmark is closed-set. The upstream JSONL also defines questions and choices for other cohorts.

## Inspect the cohort

Use Python 3.10 or later. Use the v12 AIBL JSONL from the existing mapper, or generate it from the three clinical CSVs with the mapper in this repository.

    python scripts/aibl_mapping.py --metadata-dir /path/to/private/AIBL-metadata \
      --output data/aibl_v12.jsonl
    python run_aibl.py inspect --labels data/aibl_v12.jsonl

The mapper joins the scan list, diagnosis and Global CDR by participant and visit. MCI and AD require valid observed CDR within 90 days of MRI. Normal scans have an explicit not-applicable severity and missing disease scores are masked. The reproducible 70/15/15 split is approximate and groups all visits of each participant. Groups are stratified by their highest observed diagnosis.

## Prepare Brain FM tokens

    python -m pip install -r requirements.txt

Place one floating-point NumPy array of shape [patch tokens, feature width] per scan in a directory, named exactly <Image Data ID>.npy. The width must be the same across scans. The CLI pads variable token counts and masks the padding. The supplied arrays must come from one identified frozen MRI encoder and its prescribed preprocessing.

On Seraph the NAS copy is under /data/gykwak03/AIBL/. Match the actual scan series to the mapper's Image Data ID. Convert DICOM series and prepare each volume according to the selected encoder's orientation, spatial shape, registration and intensity requirements. Supply an image_id,path CSV manifest whose paths are relative to the manifest or absolute. The following example assumes the selected model already has a local TorchScript wrapper that accepts a float32 [B, 1, D, H, W] tensor and returns [B, T, E]. Choose D, H and W from that model's input specification.

    python extract_tokens.py --manifest data/aibl_volumes.csv \
      --encoder /path/to/encoder.pt --shape D H W --output features/aibl

The extractor reads prepared 3D .npy or NIfTI volumes. Install nibabel in the environment when using NIfTI. For native encoders with another interface, export the same per-scan token arrays from their own inference pipeline and use those arrays directly. Verify that the checkpoint's pretraining data exclude AIBL before describing the test as external to the Brain FM.

## Train and evaluate on Seraph

    python run_aibl.py fit --labels data/aibl_v12.jsonl --features features/aibl \
      --model-id YOUR_ENCODER_AND_CHECKPOINT --output runs/aibl_v1 --device auto

Run in a compute allocation permitted by the cluster. The head receives image tokens only. Diagnosis labels and observed CDR values determine the training losses. The held-out evaluation always uses the predicted diagnosis for CDR routing. The validation split selects the checkpoint and fits temperatures. The test split is evaluated with and without those temperatures. Missing token files fail by default. An intentional feature subset can use --allow-missing-features, which reports missing counts while retaining the original participant assignments.

| Output | Contents |
| --- | --- |
| metrics.json | Split counts, raw and calibrated test performance, AUROC, macro F1, ECE and Brier scores for the first two stages, CDR coverage and MAE, and full-path exact accuracy |
| decision_head.pt | Model weights, input feature width and calibration temperatures |
| split_ids.json | Image IDs used for each participant-disjoint split |

Disease CDR accuracy counts a predicted control as incorrect when CDR is observed. CDR MAE uses scans with an observed score and a numeric prediction, with coverage reported beside it. The full-path metric includes controls and disease scans with a fully observed label path.

## Verification

    python -m unittest discover -s tests -v

The tests use synthetic records and tokens. Keep MRI files, metadata, features and run outputs in the research storage.
