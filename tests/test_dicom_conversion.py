from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from extract_tokens import convert_dicom
from dicom_series import is_single_stack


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

    def test_multiframe_duplicate_requires_identical_voxels_and_matching_geometry(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            first = output / "scan.nii.gz"
            second = output / "scana.nii.gz"
            data = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
            affine = np.eye(4)
            rounded_affine = affine.copy()
            rounded_affine[0, 0] += 1e-5
            nib.save(nib.Nifti1Image(data, affine), first)
            nib.save(nib.Nifti1Image(data, rounded_affine), second)

            with patch("extract_tokens.subprocess.run", return_value=CompletedProcess([], 0, "", "")):
                self.assertEqual(convert_dicom(Path("I1678671"), output), first)

                shifted_affine = affine.copy()
                shifted_affine[0, 3] = 1.
                nib.save(nib.Nifti1Image(data, shifted_affine), second)
                with self.assertRaisesRegex(ValueError, "expected one MRI series"):
                    convert_dicom(Path("I1678671"), output)

                nib.save(nib.Nifti1Image(data + 1, affine), second)
                with self.assertRaisesRegex(ValueError, "expected one MRI series"):
                    convert_dicom(Path("I1678671"), output)

    def test_inconsistent_series_numbers_require_a_complete_single_stack(self):
        from pydicom.dataset import Dataset
        from pydicom.uid import MRImageStorage

        slices = []
        for i in (1, 2, 3):
            dicom = Dataset()
            fields = {"SOPClassUID": MRImageStorage, "SOPInstanceUID": f"1.2.3.{i}",
                      "StudyInstanceUID": "1.2.4", "SeriesInstanceUID": "1.2.4.1", "FrameOfReferenceUID": "1.2.5",
                      "Manufacturer": "SIEMENS", "Rows": 4, "Columns": 5, "PixelSpacing": [1, 1],
                      "SeriesNumber": i, "InstanceNumber": i, "ImageOrientationPatient": [1, 0, 0, 0, 1, 0],
                      "ImagePositionPatient": [0, 0, i]}
            for key, value in fields.items():
                setattr(dicom, key, value)
            slices.append(dicom)
        self.assertTrue(is_single_stack(slices))

        slices[1].SeriesInstanceUID = "1.2.4.2"
        self.assertFalse(is_single_stack(slices))

        slices[1].SeriesInstanceUID = slices[0].SeriesInstanceUID
        slices[1].ImagePositionPatient = slices[0].ImagePositionPatient
        self.assertFalse(is_single_stack(slices))
