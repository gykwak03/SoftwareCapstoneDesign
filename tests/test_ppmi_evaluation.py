import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from aibl_cohort import load_cohort_spec, read_scans
from run_aibl import main
from scripts.cohort_generation import base_questions, bounded_question, make_record
from scripts.schema import target
from summarize_aibl import summarize


class PPMIEvaluationTests(unittest.TestCase):
    def test_ppmi_fit_uses_both_diagnoses_and_preserves_gds15(self):
        import torch

        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels_path = root / "PPMI.jsonl"
            questions = base_questions({"PD": "Parkinson's disease", "CN": "Control"})
            questions["gds15"] = bounded_question("What is the recorded GDS-15 total?", "GDTOTAL", 0, 15)
            records = []
            rng = np.random.default_rng(7)
            for index in range(12):
                diagnosis = "CN" if index % 2 == 0 else "PD"
                image_id = f"I{index + 100}"
                values = {"condition_present": target(diagnosis == "PD"), "diagnosis": target(diagnosis),
                          "gds15": target(None if index == 8 else index % 3)}
                records.append(make_record("PPMI", image_id, str(index), questions, values, 17))
                np.save(root / f"{image_id}.npy", rng.normal(size=(3, 8)).astype(np.float32))
            records[0]["request"]["questions"]["diagnosis"]["criteria"] = {"PD": "Parkinson's disease", "CN": "Control"}
            labels_path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")

            spec = load_cohort_spec("PPMI", labels_path)
            self.assertEqual(spec.option_ids["diagnosis"], ("CN", "PD"))
            self.assertEqual(read_scans(labels_path, spec)[8].labels, (1, 0, -1))
            counts = [len(spec.option_ids[key]) for key in spec.question_ids]
            schema = {"format": "frozen-schema-text-v1", "questions": list(spec.question_ids),
                      "schema_hash": spec.question_hash, "model_id": "synthetic-text", "revision": "test",
                      "option_ids": [list(spec.option_ids[key]) for key in spec.question_ids],
                      "question_vectors": torch.randn(3, 8), "type_ids": torch.tensor([0, 1, 2]),
                      "option_contexts": [torch.randn(n, 8) for n in counts],
                      "option_lexical": [torch.randn(n, 8) for n in counts]}
            cache, output = root / "schema.pt", root / "run"
            torch.save(schema, cache)
            argv = ["run_aibl.py", "fit", "--cohort", "PPMI", "--labels", str(labels_path), "--features", str(root),
                    "--schema-embeddings", str(cache), "--output", str(output), "--allow-unverified-features",
                    "--epochs", "1", "--device", "cpu", "--width", "16", "--heads", "4", "--layers", "1",
                    "--routing-layers", "1", "--feedforward", "32", "--diagnosis-weighting", "balanced",
                    "--select-by", "diagnosis-balanced-accuracy"]
            with patch.object(sys, "argv", argv):
                main()

            report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["cohort"], "PPMI")
            self.assertEqual(tuple(report["test_raw"]["questions"]), spec.question_ids)
            self.assertEqual(report["test_raw"]["questions"]["diagnosis"]["support"], {"CN": 1, "PD": 1})
            self.assertIn("pd_recall", report["history"][0])
            self.assertIn("cn_recall", summarize([report])["held_out_diagnosis"])
            checkpoint = torch.load(output / "decision_head.pt", weights_only=True)
            self.assertEqual(checkpoint["format"], "ppmi-joint-schema-head-v1")
            self.assertEqual(checkpoint["diagnosis_option_ids"], ["CN", "PD"])


if __name__ == "__main__":
    unittest.main()
