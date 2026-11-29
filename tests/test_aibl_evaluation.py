import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aibl_cohort import NOT_APPLICABLE, SCHEMA, Scan, parse_scan, split_scans
from aibl_metrics import auroc, decode, evaluate, fit_temperatures


def fixture(image, subject, diagnosis, cdr=None):
    normal = diagnosis == NOT_APPLICABLE
    values = (
        ("stage1_condition_present", None if diagnosis is None else not normal),
        ("stage2_diagnosis", diagnosis),
        ("stage3_severity", NOT_APPLICABLE if normal else cdr),
    )
    return {
        "schema_version": SCHEMA, "id": f"AIBL:{image}",
        "metadata": {"image_id": image, "subject_id": subject, "split_group": f"AIBL:{subject}"},
        "targets": {name: {"value": value, "observed": value is not None} for name, value in values},
    }


class EvaluationTests(unittest.TestCase):
    def test_normal_missing_and_cdr_zero_are_distinct(self):
        rows = [
            fixture("normal", "1", NOT_APPLICABLE),
            fixture("mci_missing", "2", "MCI"),
            fixture("mci_zero", "2", "MCI", 0),
            fixture("unknown", "3", None),
        ]
        self.assertEqual(
            [(scan.diagnosis, scan.cdr) for scan in map(parse_scan, rows)],
            [(0, -1), (1, -1), (1, 0), (-1, -1)],
        )
        rows[0]["targets"]["stage3_severity"]["observed"] = False
        with self.assertRaisesRegex(ValueError, "observed"):
            parse_scan(rows[0])

    def test_participant_split_keeps_diagnosis_transitions_together(self):
        scans = [
            Scan(f"i{i}-{visit}", f"AIBL:{i}", min(2, i % 3 + visit), -1)
            for i in range(60) for visit in (0, 1)
        ]
        splits = split_scans(scans, seed=17)
        self.assertEqual(splits, split_scans(scans, seed=17))
        memberships = [{scan.group for scan in rows} for rows in splits.values()]
        self.assertTrue(all(memberships))
        self.assertEqual(sum(map(len, memberships)), len(set.union(*memberships)))
        self.assertEqual(sum(map(len, splits.values())), len(scans))

    def test_test_cdr_routes_by_prediction_and_masks_unknown_targets(self):
        logits = [
            np.asarray([[0, 5], [5, 0], [0, 5], [5, 0]]),
            np.asarray([[0, 5], [5, 0], [5, 0], [0, 5]]),
            np.asarray([[[5, 0, 0, 0, 0], [0, 0, 0, 5, 0]]] * 4),
        ]
        diagnosis, cdr = np.asarray([1, 2, 1, 0]), np.asarray([0, 3, -1, -1])
        _, _, probabilities, predictions, severity = decode(logits, [1.0] * 3)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertEqual(predictions.tolist(), [2, 0, 1, 0])
        self.assertEqual(severity.tolist(), [3, -1, 0, -1])
        report = evaluate(logits, diagnosis, cdr, [1.0] * 3)
        self.assertEqual(report["stage3_disease_cdr"]["n_observed"], 2)
        self.assertEqual(report["stage3_disease_cdr"]["numeric_coverage"], 0.5)
        self.assertEqual(report["stage3_disease_cdr"]["exact_accuracy"], 0.0)
        self.assertEqual(report["fully_observed_path"]["n"], 3)
        self.assertEqual(len(fit_temperatures(logits, diagnosis, cdr)), 3)
        self.assertEqual(auroc(np.asarray([True, False]), np.asarray([0.5, 0.5])), 0.5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for end-to-end fitting")
    def test_fit_cli_with_synthetic_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, features, output = root / "labels.jsonl", root / "tokens", root / "run"
            features.mkdir()
            rows = []
            generator = np.random.default_rng(3)
            for group, diagnosis in enumerate((NOT_APPLICABLE, "MCI", "AD")):
                for index in range(6):
                    image = f"fake_{group}_{index}"
                    rows.append(fixture(image, image, diagnosis, index % 5 if group else None))
                    np.save(features / f"{image}.npy", generator.normal(size=(2 + index % 2, 8)).astype("float32"))
            labels.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "run_aibl.py", "fit", "--labels", str(labels), "--features",
                 str(features), "--output", str(output), "--model-id", "synthetic-smoke-test",
                 "--epochs", "1", "--device", "cpu"],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(result["test_calibrated"]["stage2_diagnosis"]["n"], 3)
            self.assertEqual(result["missing_labeled_features"], dict.fromkeys(("train", "validation", "test"), 0))
            self.assertTrue((output / "decision_head.pt").is_file())


if __name__ == "__main__":
    unittest.main()
