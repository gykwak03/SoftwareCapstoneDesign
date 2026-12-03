"""Recover one uniformly sampled MR stack with inconsistent DICOM series numbers."""
import warnings


def normalize_series_number(source, destination):
    """Write temporary DICOM copies only after establishing a single slice stack."""
    try:
        import pydicom
    except ImportError:
        return None

    contents = sorted(path for path in source.rglob("*") if path.is_file())
    # NIfTI companions are not part of the DICOM stack passed to the converter.
    files = [path for path in contents if not path.name.lower().endswith((".nii", ".nii.gz"))]
    if len(files) < 2 or any(path.suffix.lower() not in {".dcm", ".ima"} for path in files):
        return None

    with warnings.catch_warnings():
        # Existing anonymized UIDs may contain leading zeros. Keep the original values.
        warnings.filterwarnings("ignore", message="Invalid value for VR UI:.*", module="pydicom.valuerep")
        try:
            headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in files]
        except pydicom.errors.InvalidDicomError:
            return None
        if not is_single_stack(headers):
            return None
        destination.mkdir()
        for index, path in enumerate(files):
            dicom = pydicom.dcmread(path)
            dicom.SeriesNumber = headers[0].SeriesNumber
            dicom.save_as(destination / f"{index:06d}.dcm")
    return len(files), int(headers[0].Rows), int(headers[0].Columns)


def is_single_stack(headers):
    import numpy as np
    from pydicom.uid import MRImageStorage

    first = headers[0]
    if first.get("SOPClassUID") != MRImageStorage or first.get("Manufacturer") != "SIEMENS":
        return False
    if any(not first.get(key) for key in ("StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID",
                                         "Rows", "Columns", "PixelSpacing")):
        return False
    if any(header.get("SeriesNumber") is None or int(header.get("NumberOfFrames", 1)) != 1 for header in headers):
        return False
    if len({header.SeriesNumber for header in headers}) == 1:
        return False
    fixed = ("StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID", "SOPClassUID", "Manufacturer",
             "ImageType", "AcquisitionNumber", "TemporalPositionIdentifier", "TriggerTime", "EchoNumbers",
             "EchoTime", "RepetitionTime", "InversionTime", "FlipAngle", "ScanningSequence", "SequenceName",
             "Rows", "Columns", "ImageOrientationPatient", "PixelSpacing", "SliceThickness", "SamplesPerPixel",
             "PhotometricInterpretation", "BitsAllocated", "BitsStored", "PixelRepresentation", "RescaleSlope",
             "RescaleIntercept")
    if any(header.get(key) != first.get(key) for key in fixed for header in headers[1:]):
        return False

    sop_ids = {header.get("SOPInstanceUID") for header in headers}
    if None in sop_ids or len(sop_ids) != len(headers):
        return False
    try:
        positions = np.array([header.ImagePositionPatient for header in headers], dtype=float)
        orientation = np.asarray(first.ImageOrientationPatient, dtype=float).reshape(2, 3)
        instances = sorted(int(header.InstanceNumber) for header in headers)
    except (AttributeError, TypeError, ValueError):
        return False
    if positions.shape != (len(headers), 3) or instances != list(range(instances[0], instances[0] + len(headers))):
        return False
    if not np.allclose(orientation @ orientation.T, np.eye(2), atol=1e-4, rtol=0):
        return False
    normal = np.cross(*orientation)
    locations = positions @ normal
    order = np.argsort(locations)
    spacing = np.median(np.diff(locations[order]))
    return bool(spacing > 0.01 and np.allclose(np.diff(positions[order], axis=0), spacing * normal,
                                              atol=0.01, rtol=0))
