import copy
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
from aibl_cohort import Scan, parse_scan, read_scans, split_scans, OPTION_IDS
from aibl_metrics import auroc, evaluate, fit_temperatures
from scripts.schema import AIBL_VERSION, QUESTION_IDS, aibl_questions, target, shuffled_request, sample_choices, schema_hash
from scripts.aibl_mapping import compile_aibl, score_tier
from scripts.cohort_generation import additional, merged_measurements, number

def fixture(image, subject, diagnosis="CN", scores=(0, 0, 0)):
    values = [None if diagnosis is None else diagnosis != "CN", diagnosis, *scores]
    return {"schema_version": AIBL_VERSION, "id": f"AIBL:{image}",
            "request": shuffled_request(aibl_questions(), image),
            "metadata": {"image_id": image, "subject_id": subject, "split_group": f"AIBL:{subject}"},
            "targets": {key: target(value) for key, value in zip(QUESTION_IDS, values)}}

def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

class SchemaTests(unittest.TestCase):
    def test_normal_and_unknown_diagnosis_keep_independent_scores(self):
        normal = parse_scan(fixture("normal", "1", "CN", (1, 2, 0)))
        unknown = parse_scan(fixture("unknown", "2", None, (0, None, 1)))
        self.assertEqual(normal.labels, (1, 0, 1, 2, 0))
        self.assertEqual(unknown.labels, (-1, -1, 0, -1, 1))
        bad = fixture("bad", "3")
        bad["targets"]["cdr"]["observed"] = False
        with self.assertRaisesRegex(ValueError, "observed"):
            parse_scan(bad)

    def test_choice_shuffle_preserves_semantics_score_order_is_checked(self):
        row = fixture("a", "1", "AD")
        first = parse_scan(row)
        row["request"]["questions"]["diagnosis"]["criteria"] = dict(reversed(list(row["request"]["questions"]["diagnosis"]["criteria"].items())))
        self.assertEqual(first, parse_scan(row))
        row["request"]["questions"]["cdr"]["criteria"].reverse()
        with self.assertRaisesRegex(ValueError, "semantics"):
            parse_scan(row)

    def test_fomo_random_four_distractors_and_no_fake_aibl_choices(self):
        choices = {f"c{i}": str(i) for i in range(20)}
        sampled = sample_choices(choices, "c3", "image-a", 17)
        self.assertEqual(len(sampled), 5)
        self.assertIn("c3", sampled)
        self.assertEqual(sampled, sample_choices(choices, "c3", "image-a", 17))
        self.assertNotEqual(sampled, sample_choices(choices, "c3", "image-b", 17))
        positions = {list(sample_choices(choices, "c3", str(i))).index("c3") for i in range(40)}
        self.assertGreater(len(positions), 1)
        self.assertEqual(len(aibl_questions()["diagnosis"]["criteria"]), 3)

    def test_tier_boundaries_and_missing_codes(self):
        self.assertEqual([score_tier("CDGLOBAL", x) for x in [0, .5, 1, 2, 3, -4, .7]], [0, 1, 2, 3, 3, None, None])
        self.assertEqual([score_tier("MMSCORE", x) for x in [0, 17, 18, 23, 24, 27, 28, 30, 31]], [3, 3, 2, 2, 1, 1, 0, 0, None])
        self.assertEqual([score_tier("LDELTOTAL", x) for x in [-4, 0, 4, 5, 9, 10]], [None, 2, 2, 1, 1, 0])

    def test_mapper_time_window_inclusive_and_separate_per_assessment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_csv(root / "AIBL_filtered_1_12_2025.csv", ["Image Data ID", "Subject", "Visit", "Acq Date"], [
                {"Image Data ID": "I1", "Subject": "1", "Visit": "Base", "Acq Date": "1/1/2020"}])
            write_csv(root / "aibl_pdxconv_01-Jun-2018.csv", ["RID", "VISCODE", "DXCURREN"], [{"RID": "1", "VISCODE": "bl", "DXCURREN": "1"}])
            for filename, column, date, value in [
                ("aibl_cdr_01-Jun-2018.csv", "CDGLOBAL", "3/31/2020", ".5"),
                ("aibl_mmse_01-Jun-2018.csv", "MMSCORE", "4/1/2020", "29"),
                ("aibl_neurobat_01-Jun-2018.csv", "LDELTOTAL", "1/1/2020", "0")]:
                write_csv(root / filename, ["RID", "VISCODE", "EXAMDATE", column], [{"RID": "1", "VISCODE": "bl", "EXAMDATE": date, column: value}])
            row = compile_aibl(root)[0]
            self.assertEqual(row["targets"]["cdr"]["value"], 1)
            self.assertEqual(row["targets"]["cdr"]["date_gap_days"], 90)
            self.assertIsNone(row["targets"]["mmse"]["value"])
            self.assertEqual(row["targets"]["delayed_recall"]["value"], 2)
            self.assertEqual(row["targets"]["diagnosis"]["value"], "CN")
            self.assertEqual(row["request"]["questions"].keys(), aibl_questions().keys())

    def test_participant_split_is_reproducible_and_disjoint(self):
        scans = [Scan(f"I{i}-{v}", f"AIBL:{i}", (0, min(i % 3 + v, 2), 0, 0, 0)) for i in range(60) for v in (0, 1)]
        result = split_scans(scans, 17)
        self.assertEqual(result, split_scans(scans, 17))
        groups = [{s.group for s in rows} for rows in result.values()]
        self.assertTrue(all(groups))
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_repeated_scores_mask_conflict_and_invalid_values(self):
        result = merged_measurements([{"id": "a", "p": "40"}, {"id": "a", "p": "41"},
                                      {"id": "b", "p": "30"}, {"id": "b", "p": "30"}], "id", ["p"])
        self.assertEqual(result, {"a": {"p": ""}, "b": {"p": "30"}})
        for raw in ["539.5", "750", ".", "-999", "NaN"]:
            self.assertIsNone(number(raw, 0, 5))

    def test_mcic_scores_join_by_both_participant_and_visit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_csv(root / "MCIC_cleaned_240105.csv", ["Anonymized ID", "Subject Type", "Visit", "Positive Symptoms", "Negative Symptoms", "Disorganized Symptoms"], [
                {"Anonymized ID": "p1", "Subject Type": "Patient", "Visit": "1", "Positive Symptoms": "2", "Negative Symptoms": "3", "Disorganized Symptoms": "4"},
                {"Anonymized ID": "p1", "Subject Type": "Patient", "Visit": "2", "Positive Symptoms": "5", "Negative Symptoms": "6", "Disorganized Symptoms": "7"}])
            result = list(additional("MCICShare", root))
            self.assertEqual([r["targets"]["positive_symptoms"]["raw_score"] for r in result], ["2", "5"])
            self.assertEqual([r["targets"]["positive_symptoms"]["value"] for r in result], [0, 1])
            self.assertEqual(result[0]["metadata"]["split_group"], result[1]["metadata"]["split_group"])

class MetricTests(unittest.TestCase):
    def test_scores_are_evaluated_for_controls_and_not_gated_by_diagnosis(self):
        logits = {key: np.zeros((3, len(OPTION_IDS[key]))) for key in QUESTION_IDS}
        logits["condition_present"][:, 1] = 5
        logits["diagnosis"][:, 0] = 5
        logits["cdr"][:, 1] = 5
        labels = np.asarray([[1, 0, 1, 0, 0], [1, 0, -1, 0, 0], [0, 2, 1, -1, 2]])
        report = evaluate(logits, labels)
        cdr = report["questions"]["cdr"]
        self.assertEqual(cdr["n"], 2)
        self.assertEqual(cdr["accuracy"], 1.)
        self.assertIn("ece_10_bins", cdr)
        self.assertIn("auroc_ovr", cdr)
        self.assertIsNone(cdr["auroc_macro_ovr"])
        self.assertEqual(len(fit_temperatures(logits, labels)), 5)
        self.assertEqual(auroc([True, False], [.5, .5]), .5)

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class ModelTests(unittest.TestCase):
    @staticmethod
    def text_schema(width=8):
        import torch
        return {"format": "frozen-schema-text-v1", "questions": list(QUESTION_IDS),
                "schema_hash": schema_hash(aibl_questions()), "model_id": "synthetic-test-text", "revision": "test",
                "option_ids": [list(OPTION_IDS[k]) for k in QUESTION_IDS],
                "question_vectors": torch.randn(5, width), "type_ids": torch.tensor([0, 1, 2, 2, 2]),
                "option_contexts": [torch.randn(len(OPTION_IDS[k]), width) for k in QUESTION_IDS],
                "option_lexical": [torch.randn(len(OPTION_IDS[k]), width) for k in QUESTION_IDS]}

    def test_clef_gate_scales_cosine_and_residual_and_trains_residual_at_initialization(self):
        import torch
        from decision_head import AIBLDecisionModel, LEGACY_SCORING

        torch.set_num_threads(1)
        schema = self.text_schema()
        dims = dict(width=16, heads=4, routing_layers=1, layers=1, feedforward=32)
        current = AIBLDecisionModel(8, schema, **dims).eval()
        with torch.no_grad():
            for param in current.parameters():
                param.zero_()
            # Zero lexical prior, parallel field/option vectors, and constant residual 2.
            current.head.field_norm.bias.fill_(1)
            current.head.option_norm.bias.fill_(1)
            current.head.residual_scorer[-1].bias.fill_(2)
        legacy = AIBLDecisionModel(8, schema, scoring_mode=LEGACY_SCORING, **dims).eval()
        legacy.load_state_dict(current.state_dict())
        tokens = torch.zeros(1, 2, 8)
        mask = torch.zeros(1, 2, dtype=torch.bool)
        current_logit = current(tokens, mask)["diagnosis"][0, 0]
        legacy_logit = legacy(tokens, mask)["diagnosis"][0, 0]
        torch.testing.assert_close(current_logit, torch.tensor(1.5))
        torch.testing.assert_close(legacy_logit, torch.tensor(1.0))
        current_logit.backward()
        torch.testing.assert_close(current.head.residual_scorer[-1].bias.grad, torch.tensor([0.5]))

    def test_joint_decoder_padding_option_equivariance_and_backward(self):
        import torch
        from decision_head import AIBLDecisionModel, decision_loss
        torch.set_num_threads(1)
        torch.manual_seed(2)
        model = AIBLDecisionModel(8, self.text_schema(), width=16, heads=4, routing_layers=2, layers=2, feedforward=32).eval()
        tokens = torch.randn(2, 4, 8)
        mask = torch.tensor([[False, False, True, True], [False, False, False, False]])
        first = model(tokens, mask)
        padded = tokens.clone(); padded[0, 2:] = 1000
        second = model(padded, mask)
        shuffled = model(tokens, mask, shuffle_choice_options=True)
        for key in QUESTION_IDS:
            torch.testing.assert_close(first[key], second[key])
            torch.testing.assert_close(first[key], shuffled[key], atol=2e-6, rtol=2e-6)
        changed = model.question_vectors.clone()
        model.question_vectors[4].add_(4)
        self.assertFalse(torch.allclose(first["diagnosis"], model(tokens, mask)["diagnosis"]))
        model.question_vectors.copy_(changed)
        labels = torch.tensor([[1, 0, 1, 2, 0], [0, 2, -1, 0, 2]])
        loss = decision_loss(model(tokens, mask), labels, QUESTION_IDS)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.head.evidence_layers[0].attention.in_proj_weight.grad)

    def test_missing_target_does_not_change_other_field_losses(self):
        import torch
        from decision_head import decision_loss
        outputs = {key: torch.zeros(2, len(OPTION_IDS[key]), requires_grad=True) for key in QUESTION_IDS}
        labels = torch.full((2, 5), -1)
        labels[:, 2] = torch.tensor([0, 1])
        loss = decision_loss(outputs, labels, QUESTION_IDS)
        loss.backward()
        self.assertIsNone(outputs["diagnosis"].grad)
        self.assertIsNotNone(outputs["cdr"].grad)

    def test_official_backbone_tuple_and_local_loader(self):
        import torch
        from extract_tokens import spatial_tokens, load_neurojepa
        tokens = torch.ones(1, 4, 8)
        self.assertEqual(spatial_tokens((tokens, None)).shape, (4, 8))
        with self.assertRaisesRegex(ValueError, "spatial_tokens"):
            spatial_tokens(torch.ones(1, 8))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").write_bytes(b"test")
            encoder = torch.nn.Linear(2, 2)
            loader = mock.Mock(return_value=encoder)
            module = type(sys)("neurojepa.utils.init_utils"); module.load_backbone_from_hf = loader
            with mock.patch.dict(sys.modules, {"neurojepa.utils.init_utils": module}):
                loaded = load_neurojepa(root, torch.device("cpu"))
            loader.assert_called_once_with(str(root), device="cpu", strict=True)
            self.assertFalse(loaded.training)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))

    def test_fit_cli_five_question_end_to_end(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, features, output = root / "labels.jsonl", root / "tokens", root / "run"
            features.mkdir()
            records, rng = [], np.random.default_rng(3)
            for group, dx in enumerate(("CN", "MCI", "AD")):
                for i in range(8):
                    image = f"fake_{group}_{i}"
                    records.append(fixture(image, image, dx, (i % 4, i % 3, i % 4)))
                    np.save(features / f"{image}.npy", rng.normal(size=(3 + i % 2, 8)).astype("float32"))
            labels.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            cache = root / "schema.pt"
            torch.save(self.text_schema(), cache)
            import os
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            run = subprocess.run([sys.executable, "run_aibl.py", "fit", "--labels", str(labels), "--features", str(features),
                                  "--schema-embeddings", str(cache), "--output", str(output), "--allow-unverified-features",
                                  "--epochs", "1", "--device", "cpu", "--width", "16", "--heads", "4", "--layers", "1",
                                  "--routing-layers", "1", "--feedforward", "32"],
                                 cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual(set(report["test_calibrated"]["questions"]), set(QUESTION_IDS))
            self.assertEqual(report["test_calibrated"]["questions"]["cdr"]["n"], 3)
            checkpoint = torch.load(output / "decision_head.pt", weights_only=True)
            self.assertEqual(checkpoint["format"], "aibl-joint-schema-head-v1")
            self.assertEqual(checkpoint["head_config"]["scoring_mode"], "clef_sigmoid")
            self.assertEqual(report["head_config"]["scoring_mode"], "clef_sigmoid")

if __name__ == "__main__":
    unittest.main()
