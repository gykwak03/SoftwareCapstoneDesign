import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from extract_tokens import atomic_json, digest, export_locked, results


class ParallelExtractionTests(unittest.TestCase):
    def make_scan(self, root, identifier):
        source = root / f"{identifier}.nii"
        source.write_bytes(identifier.encode())
        destination = root / f"{identifier}.npy"
        np.save(destination, np.ones((2, 3), dtype="float16"), allow_pickle=False)
        entry = {"shape": [2, 3], "sha256": digest(destination),
                 "source_sha256": digest(source), "encoder_seconds": 0.1}
        return identifier, source, destination, entry

    def test_four_spawned_workers_verify_each_cached_scan_once(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = [self.make_scan(root, f"I{i}") for i in range(9)]
            devices = ["cpu"] * 4
            found = list(results(tasks, devices, root, "float16"))
            self.assertCountEqual(found, [(task[0], None, None) for task in tasks])

            tasks[3][1].write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError, r"source MRI/DICOM series changed: I3"):
                list(results(tasks, devices, root, "float16"))

    def test_resume_keeps_committed_and_pending_tokens_and_recomputes_legacy_orphan(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = [self.make_scan(root, f"I{i}") for i in range(3)]
            volumes = {identifier: source for identifier, source, _, _ in tasks}
            manifest = root / "feature_manifest.json"
            provenance = {"encoder_kind": "neuro-jepa", "checkpoint_sha256": "same-checkpoint"}
            atomic_json(manifest, {**provenance, "finalized": False, "images": {"I0": tasks[0][3]}})
            atomic_json(root / ".pending-token.json", {"image_id": "I1", "entry": tasks[1][3]})
            args = SimpleNamespace(output=root, checkpoint=root, storage_dtype="float16", resume=True)

            outcome = (np.zeros((2, 3), dtype="float16"), 0.2, {"dicom_spacing_equalized": True})
            with patch("extract_tokens.TokenWorker.encode", return_value=outcome) as encode:
                export_locked(args, volumes, provenance, ["cpu"])

            encode.assert_called_once_with(tasks[2][1], "I2")
            final = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertTrue(final["finalized"])
            self.assertEqual(set(final["images"]), set(volumes))
            self.assertEqual(final["images"]["I0"], tasks[0][3])
            self.assertEqual(final["images"]["I1"], tasks[1][3])
            self.assertEqual(final["images"]["I2"]["sha256"], digest(tasks[2][2]))
            self.assertTrue(final["images"]["I2"]["dicom_spacing_equalized"])
            self.assertFalse((root / ".pending-token.json").exists())
            backup, = root.glob(".interrupted-*/I2.npy")
            self.assertEqual(digest(backup), tasks[2][3]["sha256"])
