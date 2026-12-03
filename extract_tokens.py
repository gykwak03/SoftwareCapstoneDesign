"""Export spatial tokens from the locally downloaded Neuro-JEPA checkpoint."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from aibl_cohort import IMAGE_ID
from dicom_series import normalize_series_number

DEFAULT_CHECKPOINT = "/data/gykwak03/models/neuro-jepa-base"
PREPROCESS_VERSION = "official-neurojepa-loading-vit3d-test-v1"
DICOM_EQUALIZED_OUTPUTS = {f"scan_Eq{suffix}{ext}" for suffix in ("", "_1") for ext in (".nii", ".nii.gz")}
NORMALIZED_SERIES_OUTPUT = "series-number-normalized"

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def source_digest(path):
    path = Path(path)
    if path.is_file():
        return digest(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("empty DICOM series directory")
    result = hashlib.sha256()
    for file in files:
        result.update(str(file.relative_to(path)).encode())
        result.update(bytes.fromhex(digest(file)))
    return result.hexdigest()

def implementation_fingerprint():
    import neurojepa
    root = Path(next(iter(neurojepa.__path__)))
    result = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        result.update(str(file.relative_to(root)).encode())
        result.update(bytes.fromhex(digest(file)))
    return result.hexdigest()

def atomic_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def read_manifest(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "path"]:
            raise ValueError("manifest header must be image_id,path")
        for row in reader:
            identifier = row["image_id"]
            if None in row or not identifier or not IMAGE_ID.fullmatch(identifier) or not row["path"] or identifier in rows:
                raise ValueError(f"invalid or duplicate manifest image at line {reader.line_num}")
            source = Path(row["path"])
            source = source if source.is_absolute() else path.parent / source
            if not source.exists():
                raise ValueError(f"missing volume/DICOM directory for {identifier}")
            rows[identifier] = source.resolve()
    if not rows:
        raise ValueError("empty image manifest")
    return rows

def load_neurojepa(checkpoint, device):
    checkpoint = Path(checkpoint)
    for filename in ("config.json", "model.safetensors"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"missing local checkpoint file: {checkpoint / filename}")
    from neurojepa.utils.init_utils import load_backbone_from_hf
    model = load_backbone_from_hf(str(checkpoint), device=str(device), strict=True)
    return model.eval().requires_grad_(False)

def build_preprocess(checkpoint):
    from neurojepa.data.transforms import loading_transforms, vit3d_transforms
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    shape = config.get("model", {}).get("img_size")
    if not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("invalid model.img_size in checkpoint config")
    cfg = SimpleNamespace(data=SimpleNamespace(img_size=shape))
    return loading_transforms(roi=shape, spacing=(1., 1., 1.), model_name="vit"), vit3d_transforms(cfg, mode="test"), shape

def spatial_tokens(output):
    import torch
    # The official backbone returns (feature_tokens, moe_scores).
    values = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(values, torch.Tensor) or values.ndim != 3 or values.shape[0] != 1 or min(values.shape[1:]) < 1:
        raise ValueError("Neuro-JEPA must return nonempty [1, spatial_tokens, feature_width]")
    if not torch.isfinite(values).all():
        raise ValueError("non-finite Neuro-JEPA tokens")
    return values[0]

def convert_dicom(source, destination, *, image_id=None, normalize_series=True):
    label = image_id if image_id is not None else source.name
    try:
        completed = subprocess.run(["dcm2niix", "-z", "y", "-b", "n", "-f", "scan", "-o", str(destination), str(source)],
                                   capture_output=True, text=True, check=False)
    except OSError as error:
        raise ValueError(f"{label}: could not run dcm2niix: {error}") from error
    log = completed.stdout.splitlines() + completed.stderr.splitlines()
    diagnostic = "\n".join(log[-10:])
    if completed.returncode:
        raise ValueError(f"{label}: dcm2niix exited with code {completed.returncode}\n{diagnostic}")
    volumes = sorted([*destination.glob("*.nii.gz"), *destination.glob("*.nii")])
    if len(volumes) == 1:
        return volumes[0]

    # dcm2niix can write both the original grid and an interpolated, equal-spacing
    # copy for one DICOM series (nii_saveNII3Deq). Preserve the old single-output path.
    files = {path.name for path in volumes}
    conversions = [line for line in log if "Convert " in line and " DICOM as " in line]
    varying_spacing = any("interslice distance varies" in line.lower() for line in log)
    for equalized_name in sorted(files & DICOM_EQUALIZED_OUTPUTS):
        extension = ".nii.gz" if equalized_name.endswith(".nii.gz") else ".nii"
        if files == {f"scan{extension}", equalized_name} and len(conversions) == 1 and varying_spacing:
            corrected = destination / equalized_name
            validate_equalized_volume(corrected, destination / f"scan{extension}", label)
            print(f"{label}: dcm2niix selected equal-spacing volume {corrected.name}", flush=True)
            return corrected
    if len(volumes) == 2 and duplicate_volumes(*volumes):
        print(f"{label}: dcm2niix produced two equivalent volumes; selected {volumes[0].name}", flush=True)
        return volumes[0]
    if len(volumes) > 1 and normalize_series:
        normalized = destination / "dicom-with-uniform-series-number"
        expected_shape = normalize_series_number(source, normalized)
        if expected_shape is not None:
            import nibabel as nib

            output = destination / NORMALIZED_SERIES_OUTPUT
            output.mkdir()
            volume = convert_dicom(normalized, output, image_id=label, normalize_series=False)
            if sorted(nib.load(volume).shape) != sorted(expected_shape):
                raise ValueError(f"{label}: normalized DICOM volume does not contain the expected slice grid")
            print(f"{label}: normalized inconsistent SeriesNumber across one verified DICOM stack", flush=True)
            return volume
    raise ValueError(f"{label}: dcm2niix produced {len(volumes)} NIfTI files ({', '.join(sorted(files)) or 'none'}); "
                     f"expected one MRI series\n{diagnostic}")


def duplicate_volumes(first, second):
    """Accept duplicate DICOM representations only when geometry and scaled voxels agree."""
    import nibabel as nib
    import numpy as np

    a, b = nib.load(first), nib.load(second)
    # Multiframe and single-frame exports can differ in affine rounding.
    return (len(a.shape) == 3 and a.shape == b.shape
            and np.allclose(a.affine, b.affine, rtol=0., atol=1e-4)
            and np.array_equal(np.asanyarray(a.dataobj), np.asanyarray(b.dataobj)))


def validate_equalized_volume(corrected, original, label):
    import nibabel as nib
    import numpy as np

    image = nib.load(corrected)
    original_shape = nib.load(original).shape
    if (len(image.shape) != 3 or image.shape[:2] != original_shape[:2] or min(image.shape) < 2
            or not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8):
        raise ValueError(f"{label}: equal-spacing NIfTI has invalid 3D geometry")

class TokenWorker:
    def __init__(self, checkpoint, device, storage_dtype):
        self.checkpoint = checkpoint
        self.device = device
        self.storage_dtype = storage_dtype
        self.encoder = None

    def process(self, task):
        identifier, source, destination, cached = task
        input_hash = source_digest(source)
        if cached is not None:
            if not destination.is_file() or digest(destination) != cached.get("sha256"):
                raise ValueError(f"cache file changed or missing: {identifier}")
            if input_hash != cached.get("source_sha256"):
                raise ValueError(f"source MRI/DICOM series changed: {identifier}")
            return identifier, None, None
        if destination.exists():
            raise ValueError(f"untracked token file: {identifier}")
        array, elapsed, conversion = self.encode(source, identifier)
        entry = {"shape": list(array.shape), "source_sha256": input_hash, "encoder_seconds": elapsed, **conversion}
        return identifier, array, entry

    def encode(self, source, identifier):
        import numpy as np
        import torch

        device = torch.device(self.device)
        if self.encoder is None:
            if device.type == "cuda":
                torch.cuda.set_device(device)
            self.encoder = load_neurojepa(self.checkpoint, device)
            self.preprocess, self.augment, self.shape = build_preprocess(self.checkpoint)
        with torch.inference_mode(), tempfile.TemporaryDirectory(prefix="aibl-series-") as temporary:
            is_dicom = source.is_dir()
            volume_path = convert_dicom(source, Path(temporary), image_id=identifier) if is_dicom else source
            conversion = {}
            if is_dicom and volume_path.name in DICOM_EQUALIZED_OUTPUTS:
                conversion["dicom_spacing_equalized"] = True
            if is_dicom and volume_path.parent.name == NORMALIZED_SERIES_OUTPUT:
                conversion["dicom_series_number_normalized"] = True
            if not volume_path.name.lower().endswith((".nii", ".nii.gz")):
                raise ValueError("supply NIfTI volumes or single-series DICOM directories; affine is required")
            sample = self.augment(self.preprocess({"image": str(volume_path)}))
            values = sample["image"].as_tensor() if hasattr(sample["image"], "as_tensor") else sample["image"]
            if tuple(values.shape) != (1, *self.shape) or not torch.isfinite(values).all():
                raise ValueError(f"unexpected preprocessed volume for {identifier}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            tokens = spatial_tokens(self.encoder(values.unsqueeze(0).float().to(device)))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            array = tokens.float().cpu().numpy().astype(self.storage_dtype)
        if not np.isfinite(array).all():
            raise ValueError("token overflow in selected storage dtype; use float32")
        return array, elapsed, conversion


def init_worker(checkpoint, device, storage_dtype):
    global _worker
    _worker = TokenWorker(checkpoint, device, storage_dtype)


def process_scan(task):
    return _worker.process(task)


def results(tasks, devices, checkpoint, storage_dtype):
    if len(devices) == 1:
        worker = TokenWorker(checkpoint, devices[0], storage_dtype)
        yield from map(worker.process, tasks)
        return

    # Spawn avoids inheriting CUDA state. One outstanding scan per GPU bounds RAM.
    tasks = iter(tasks)
    context = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        pending = {}
        for device, task in zip(devices, tasks):
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=init_worker,
                initargs=(checkpoint, device, storage_dtype),
            ))
            pending[pool.submit(process_scan, task)] = pool
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pool = pending.pop(future)
                yield future.result()
                task = next(tasks, None)
                if task is not None:
                    pending[pool.submit(process_scan, task)] = pool


def select_devices(requested, gpu_count):
    import torch

    if gpu_count < 1:
        raise ValueError("--gpus must be at least 1")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    if gpu_count > 1 and (device.type != "cuda" or device.index is not None):
        raise ValueError("multiple GPUs require --device cuda or auto with CUDA available")
    if device.type == "cuda":
        first = device.index if device.index is not None else 0
        available = torch.cuda.device_count()
        if first + gpu_count > available:
            raise ValueError(f"requested {gpu_count} CUDA GPU(s) from index {first}, but only {available} visible")
        return [f"cuda:{i}" for i in range(first, first + gpu_count)]
    return [str(device)]


@contextmanager
def cache_lock(output):
    with (output / ".extract.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as error:
            raise ValueError(f"token cache is already in use: {output}") from error
        yield


def finish_token(output, manifest_path, state, volumes):
    journal = output / ".pending-token.json"
    if not journal.is_file():
        return
    pending = json.loads(journal.read_text(encoding="utf-8"))
    identifier, entry = pending["image_id"], pending["entry"]
    if identifier not in volumes or state["images"].get(identifier, entry) != entry:
        raise ValueError("pending token does not match the current cache")
    staged = output / ".pending-token.tmp"
    destination = output / f"{identifier}.npy"
    candidate = destination if destination.is_file() else staged
    if not candidate.is_file() or digest(candidate) != entry["sha256"]:
        raise ValueError(f"pending token file changed or missing: {identifier}")
    if candidate == staged:
        os.replace(staged, destination)
    state["images"][identifier] = entry
    atomic_json(manifest_path, state)
    journal.unlink()


def preserve_interrupted_legacy_token(output, volumes, state):
    # The previous exporter could be stopped after renaming one token, but before
    # recording its source hash. Preserve those bytes and recompute that MRI.
    untracked = [path for path in output.glob("*.npy") if path.stem not in state["images"]]
    if not untracked:
        return
    if len(untracked) != 1 or untracked[0].stem not in volumes:
        raise ValueError("cache contains unexpected untracked token files")
    path = untracked[0]
    backup = Path(tempfile.mkdtemp(prefix=".interrupted-", dir=output)) / path.name
    path.rename(backup)
    print(f"Preserved interrupted token {path.name}; it will be extracted again", flush=True)


def export_tokens(args):
    devices = select_devices(args.device, getattr(args, "gpus", 1))
    volumes = read_manifest(args.manifest)
    provenance = {"encoder_kind": "neuro-jepa", "checkpoint_path": str(args.checkpoint),
                  "checkpoint_sha256": digest(args.checkpoint / "model.safetensors"),
                  "config_sha256": digest(args.checkpoint / "config.json"),
                  "image_manifest_sha256": digest(args.manifest), "preprocess_version": PREPROCESS_VERSION,
                  "storage_dtype": args.storage_dtype, "neurojepa_source_sha256": implementation_fingerprint(),
                  "runtime_versions": {name: importlib.metadata.version(name) for name in
                                       ("torch", "numpy", "monai", "nibabel", "neurojepa")},
                  "python_version": sys.version.split()[0]}
    args.output.mkdir(parents=True, exist_ok=True)
    with cache_lock(args.output):
        export_locked(args, volumes, provenance, devices)


def export_locked(args, volumes, provenance, devices):
    import numpy as np

    manifest_path = args.output / "feature_manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume or any(previous.get(k) != v for k, v in provenance.items()):
            raise ValueError("cache exists or provenance changed; use --resume for an identical extraction")
    elif any(args.output.glob("*.npy")) or (args.output / ".pending-token.json").exists():
        raise ValueError("existing token arrays have no provenance manifest; use a clean output directory")
    state = {**provenance, "finalized": False, "images": previous.get("images", {})}
    if not set(state["images"]) <= set(volumes):
        raise ValueError("token cache contains IDs absent from the input manifest")
    atomic_json(manifest_path, state)
    finish_token(args.output, manifest_path, state, volumes)
    if previous and previous.get("finalized") is not True:
        preserve_interrupted_legacy_token(args.output, volumes, state)
    cached = state["images"].copy()
    tasks = ((i, source, args.output / f"{i}.npy", cached.get(i)) for i, source in volumes.items())
    print(f"Extracting with {', '.join(devices)}; verifying {len(cached)} cached tokens, "
          f"{len(volumes) - len(cached)} to extract", flush=True)
    verified = 0
    for identifier, array, entry in results(tasks, devices, args.checkpoint, args.storage_dtype):
        if array is None:
            verified += 1
            if verified % 100 == 0 or verified == len(cached):
                print(f"Verified {verified}/{len(cached)} cached tokens", flush=True)
            continue
        staged = args.output / ".pending-token.tmp"
        with staged.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        entry["sha256"] = digest(staged)
        atomic_json(args.output / ".pending-token.json", {"image_id": identifier, "entry": entry})
        finish_token(args.output, manifest_path, state, volumes)
        print(f"{identifier}: {array.shape} tokens, encoder {entry['encoder_seconds']:.3f}s", flush=True)
    state["finalized"] = True
    atomic_json(manifest_path, state)
    print(f"Exported {len(state['images'])} Neuro-JEPA token arrays")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument("--gpus", type=int, default=1, help="number of visible CUDA GPUs to use for extraction")
    parallel.add_argument("--4", dest="gpus", action="store_const", const=4, help="shorthand for --gpus 4")
    parser.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        export_tokens(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
