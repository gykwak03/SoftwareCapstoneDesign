from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from extract_tokens import convert_dicom


class DicomConversionTests(unittest.TestCase):
    def test_one_series_with_variable_spacing_uses_the_corrected_volume(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            original = output / "scan.nii.gz"
            corrected = output / "scan_Eq_1.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros((4, 5, 9), dtype="float32"), np.eye(4)), original)
            nib.save(nib.Nifti1Image(np.zeros((4, 5, 10), dtype="float32"), np.eye(4)), corrected)
            conversion = f"Convert 9 DICOM as {output / 'scan'} (4x5x9x1)\n"
            warning = "Warning: Interslice distance varies in this volume (incompatible with NIfTI format).\n"
            with patch("extract_tokens.subprocess.run", return_value=CompletedProcess([], 0, conversion, warning)):
                self.assertEqual(convert_dicom(Path("I132856"), output), corrected)

            # Filenames alone are insufficient to establish that there was one series.
            with patch("extract_tokens.subprocess.run", return_value=CompletedProcess([], 0, conversion * 2, warning)):
                with self.assertRaisesRegex(ValueError, r"I132856: dcm2niix produced 2 NIfTI files.*scan_Eq_1"):
                    convert_dicom(Path("I132856"), output)

            (output / "scan_other.nii.gz").touch()
            with patch("extract_tokens.subprocess.run", return_value=CompletedProcess([], 0, conversion, warning)):
                with self.assertRaisesRegex(ValueError, r"I132856: dcm2niix produced 3 NIfTI files.*scan_other"):
                    convert_dicom(Path("I132856"), output)
