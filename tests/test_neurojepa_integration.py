"""Offline integration with official code and a synthetic tiny checkpoint, not Base weights."""
import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("neurojepa", "monai", "nibabel", "safetensors"))

@unittest.skipUnless(AVAILABLE, "Install the official Neuro-JEPA package and inference requirements")
class NeuroJepaIntegrationTests(unittest.TestCase):
    def test_official_local_safetensors_preprocess_export_and_resume(self):
        import csv
        import numpy as np
        import nibabel as nib
        import torch
        from safetensors.torch import save_file
        from neurojepa.models.vision_transformer import vit_tiny
        from neurojepa.utils import init_utils
        from extract_tokens import export_tokens
        torch.set_num_threads(1)
        # A small synthetic architecture tests the official loader without gated pretrained weights.
        config = {"model": {"backbone_name": "vit_tiny", "img_size": [16, 16, 16],
                            "patch_size": [8, 8, 8], "in_chans": 1, "use_moe": False}}
        encoder = vit_tiny(img_size=[16, 16, 16], patch_size=[8, 8, 8], in_chans=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "synthetic_tiny"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
            save_file(encoder.state_dict(), checkpoint / "model.safetensors")
            source = root / "I1.nii.gz"
            volume = np.zeros((32, 36, 32), dtype="float32")
            volume[4:-4, 4:-4, 4:-4] = np.random.default_rng(2).uniform(.1, 1., size=(24, 28, 24))
            nib.save(nib.Nifti1Image(volume, np.diag([-1.5, -1.5, 1.5, 1.])), source)
            manifest = root / "images.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.writer(stream); writer.writerow(["image_id", "path"]); writer.writerow(["I1", str(source)])
            args = SimpleNamespace(manifest=manifest, checkpoint=checkpoint, output=root / "tokens",
                                   storage_dtype="float16", device="cpu", resume=False)
            previous = init_utils.logger.level
            init_utils.logger.setLevel(logging.ERROR)
            try:
                export_tokens(args)
                result = np.load(args.output / "I1.npy", allow_pickle=False)
                self.assertEqual(result.shape, (8, 192))
                data = json.loads((args.output / "feature_manifest.json").read_text())
                self.assertTrue(data["finalized"])
                self.assertEqual(data["encoder_kind"], "neuro-jepa")
                self.assertEqual(len(data["images"]["I1"]["source_sha256"]), 64)
                args.resume = True
                export_tokens(args)
                self.check_joint_prediction(root, checkpoint, manifest, data)
                volume[10, 10, 10] = .123
                nib.save(nib.Nifti1Image(volume, np.diag([-1.5, -1.5, 1.5, 1.])), source)
                with self.assertRaisesRegex(ValueError, "source MRI/DICOM series changed"):
                    export_tokens(args)
            finally:
                init_utils.logger.setLevel(previous)

    def check_joint_prediction(self, root, checkpoint, manifest, provenance):
        import torch
        from aibl_cohort import OPTION_IDS
        from scripts.schema import AIBL_VERSION, QUESTION_IDS, aibl_questions, schema_hash
        from decision_head import AIBLDecisionModel, AIBLLinearDiagnosisModel, LEGACY_SCORING
        from predict_aibl import predict
        # Synthetic schema vectors test wiring only; production uses frozen MiniLM.
        counts = [len(OPTION_IDS[key]) for key in QUESTION_IDS]
        schema = {"format": "frozen-schema-text-v1", "questions": list(QUESTION_IDS),
                  "schema_hash": schema_hash(aibl_questions()), "model_id": "synthetic-test-text",
                  "revision": "test", "option_ids": [list(OPTION_IDS[key]) for key in QUESTION_IDS],
                  "question_vectors": torch.randn(5, 8), "type_ids": torch.tensor([0, 1, 2, 2, 2]),
                  "option_contexts": [torch.randn(n, 8) for n in counts],
                  "option_lexical": [torch.randn(n, 8) for n in counts]}
        head = AIBLDecisionModel(192, schema, width=16, heads=4, routing_layers=1, layers=1, feedforward=32,
                                 scoring_mode=LEGACY_SCORING)
        legacy_config = dict(head.head.config)
        del legacy_config["scoring_mode"]
        head_path = root / "synthetic_head.pt"
        artifact = {"format": "aibl-joint-schema-head-v1", "label_schema": AIBL_VERSION,
                    "schema": schema, "head_config": legacy_config, "state_dict": head.state_dict(),
                    "encoder": {k: v for k, v in provenance.items() if k != "images"},
                    "temperatures": {key: 1. for key in QUESTION_IDS}}
        torch.save(artifact, head_path)
        args = SimpleNamespace(head=head_path, checkpoint=checkpoint, manifest=manifest,
                               output=root / "predictions.jsonl", device="cpu", limit=None, warmup=0)
        predict(args)
        result = json.loads(args.output.read_text())
        self.assertEqual(result["image_id"], "I1")
        self.assertEqual(list(result["answers"]), list(QUESTION_IDS))
        self.assertIsInstance(result["answers"]["condition_present"]["value"], bool)
        for key in QUESTION_IDS:
            probabilities = result["answers"][key]["probabilities"]
            self.assertEqual(list(probabilities), list(OPTION_IDS[key]))
            self.assertAlmostEqual(sum(probabilities.values()), 1., places=5)
        runtime = json.loads(args.output.with_suffix(".runtime.json").read_text())
        self.assertTrue(runtime["includes_mri_encoding"])
        self.assertEqual(runtime["scoring_mode"], LEGACY_SCORING)
        self.assertEqual(runtime["scans"], 1)
        self.assertGreater(runtime["encoder_and_head_seconds"], 0.)

        linear = AIBLLinearDiagnosisModel(192, len(OPTION_IDS["diagnosis"]))
        for name, changes in (
                ("clef", {}),
                ("linear", {"format": "aibl-linear-diagnosis-v1", "head_config": linear.config,
                            "state_dict": linear.state_dict(), "schema": None})):
            with self.subTest(diagnosis_head=name):
                args.output = root / f"{name}_diagnosis.jsonl"
                torch.save({**artifact, **changes, "trained_questions": ["diagnosis"],
                            "diagnosis_option_ids": list(OPTION_IDS["diagnosis"]),
                            "temperatures": {"diagnosis": 1.}}, head_path)
                predict(args)
                answers = json.loads(args.output.read_text())["answers"]
                self.assertEqual(list(answers), ["diagnosis"])
                self.assertEqual(list(answers["diagnosis"]["probabilities"]), list(OPTION_IDS["diagnosis"]))

        artifact["encoder"]["checkpoint_sha256"] = "wrong-weight-checksum"
        torch.save(artifact, head_path)
        args.output = root / "rejected.jsonl"
        with self.assertRaisesRegex(ValueError, "weights/config differ"):
            predict(args)
        self.assertFalse(args.output.exists())

if __name__ == "__main__":
    unittest.main()
