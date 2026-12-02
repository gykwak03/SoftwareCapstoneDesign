import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aibl_cohort import CANONICAL, OPTION_IDS, Scan
from run_aibl import STANDARD_DEFAULTS, cosine_lr_factor, fit, set_fit_defaults
from scripts.schema import QUESTION_IDS, schema_hash
from summarize_aibl import summarize


def compact_settings(**overrides):
    values = dict.fromkeys(STANDARD_DEFAULTS)
    values.update(head="clef", preset="compact", objective=None, warmup_ratio=None)
    values.update(overrides)
    settings = SimpleNamespace(**values)
    set_fit_defaults(settings)
    return settings


class CompactTrainingTests(unittest.TestCase):
    def test_compact_defaults_and_explicit_override(self):
        args = compact_settings(batch_size=8)
        self.assertEqual((args.width, args.feedforward, args.routing_layers, args.layers, args.heads),
                         (384, 1536, 1, 1, 6))
        self.assertEqual((args.dropout, args.weight_decay, args.learning_rate, args.batch_size), (.2, .05, 5e-5, 8))
        self.assertEqual((args.diagnosis_weighting, args.select_by, args.patience),
                         ("balanced", "diagnosis-balanced-accuracy", 6))
        self.assertEqual(compact_settings(lr_schedule="constant").warmup_ratio, 0.)

    def test_scheduler_warmup_increases_and_cosine_reaches_floor(self):
        factors = [cosine_lr_factor(step, 8, 3) for step in range(8)]
        self.assertEqual(factors[:3], [1 / 3, 2 / 3, 1.])
        self.assertEqual(factors[3:], sorted(factors[3:], reverse=True))
        self.assertAlmostEqual(factors[-1], .1)
        self.assertEqual(cosine_lr_factor(0, 1, 0), 1.)

    def test_fit_stops_on_validation_plateau_and_records_losses(self):
        import torch

        with TemporaryDirectory() as directory:
            root = Path(directory)
            counts = [len(OPTION_IDS[key]) for key in QUESTION_IDS]
            schema = {"format": "frozen-schema-text-v1", "questions": list(QUESTION_IDS),
                      "schema_hash": schema_hash(CANONICAL), "model_id": "synthetic", "revision": "test",
                      "option_ids": [list(OPTION_IDS[key]) for key in QUESTION_IDS],
                      "question_vectors": torch.randn(5, 8), "type_ids": torch.tensor([0, 1, 2, 2, 2]),
                      "option_contexts": [torch.randn(n, 8) for n in counts],
                      "option_lexical": [torch.randn(n, 8) for n in counts]}
            schema_path = root / "schema.pt"
            torch.save(schema, schema_path)
            args = compact_settings(seed=17, train_seed=23, output=root / "run", features=root,
                                    labels=root / "labels.jsonl", schema_embeddings=schema_path,
                                    allow_unverified_features=True, allow_missing_features=False,
                                    device="cpu", width=16, heads=4, feedforward=32, batch_size=2,
                                    epochs=5, warmup_ratio=.4, patience=2)
            args.labels.write_text("synthetic fixture", encoding="utf-8")
            splits = {}
            for split in ("train", "validation", "test"):
                scans = [Scan(f"{split}_{dx}", f"person_{split}_{dx}", (int(dx == 0), dx, 0, 0, 0))
                         for dx in range(3)]
                splits[split] = scans
                for scan in scans:
                    np.save(root / f"{scan.image_id}.npy", np.ones((2, 8), dtype=np.float32))

            def constant_predictions(model, loader, device, question_ids):
                labels = np.concatenate([targets.numpy() for _, _, targets in loader])
                outputs = {key: np.zeros((len(labels), len(OPTION_IDS[key]))) for key in question_ids}
                return outputs, labels, 0.

            with patch("run_aibl.collect", side_effect=constant_predictions):
                fit(args, splits)
            report = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual((report["seed"], report["train_seed"], report["best_epoch"]), (17, 23, 1))
            self.assertTrue(report["training"]["stopped_early"])
            self.assertEqual(report["training"]["epochs_completed"], 3)
            self.assertEqual(report["training"]["warmup_steps"], 4)
            self.assertAlmostEqual(report["history"][0]["learning_rate_start"], 5e-5 / 4)
            self.assertTrue(all(np.isfinite(row["train_loss"]) for row in report["history"]))

    def test_seed_summary_keeps_metrics_and_rejects_duplicate_runs(self):
        base = {"training": {"preset": "compact"}, "labels_sha256": "labels", "encoder": {}, "head_config": {},
                "seed": 17, "best_epoch": 8}
        reports = []
        for seed, score in ((17, .5), (23, .7)):
            diagnosis = {"accuracy": score, "balanced_accuracy": score, "macro_f1": score,
                         "recall_by_class": {"MCI": score}}
            reports.append({**base, "train_seed": seed, "test_calibrated": {"questions": {"diagnosis": diagnosis}}})
        result = summarize(reports)
        self.assertEqual([item["split_seed"] for item in result["runs"]], [17, 17])
        self.assertAlmostEqual(result["held_out_diagnosis"]["mci_recall"]["mean"], .6)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([reports[0], reports[0]])


if __name__ == "__main__":
    unittest.main()
