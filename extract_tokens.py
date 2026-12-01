"""Export spatial tokens from the locally downloaded Neuro-JEPA checkpoint."""
import argparse
import csv
import hashlib
import json
import os
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from aibl_cohort import IMAGE_ID

DEFAULT_CHECKPOINT = "/data/gykwak03/models/neuro-jepa-base"
PREPROCESS_VERSION = "official-neurojepa-loading-vit3d-test-v1"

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

def convert_dicom(source, destination):
    completed = subprocess.run(["dcm2niix", "-z", "y", "-b", "n", "-f", "scan", "-o", str(destination), str(source)],
                               capture_output=True, text=True, check=False)
    if completed.returncode:
        raise ValueError("dcm2niix failed; inspect the source series and converter installation")
    volumes = list(destination.glob("*.nii.gz")) + list(destination.glob("*.nii"))
    if len(volumes) != 1:
        raise ValueError("DICOM entry produced multiple/no volumes; manifest must identify one MRI series")
    return volumes[0]

def export_tokens(args):
    import numpy as np
    import torch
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
    manifest_path = args.output / "feature_manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume or any(previous.get(k) != v for k, v in provenance.items()):
            raise ValueError("cache exists or provenance changed; use --resume for an identical extraction")
    elif any(args.output.glob("*.npy")):
        raise ValueError("existing token arrays have no provenance manifest; use a clean output directory")
    state = {**provenance, "finalized": False, "images": previous.get("images", {})}
    atomic_json(manifest_path, state)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    encoder = load_neurojepa(args.checkpoint, device)
    preprocess, augment, shape = build_preprocess(args.checkpoint)
    with torch.inference_mode():
        for identifier, source in volumes.items():
            destination = args.output / f"{identifier}.npy"
            input_hash = source_digest(source)
            if identifier in state["images"]:
                if not destination.is_file() or digest(destination) != state["images"][identifier]["sha256"]:
                    raise ValueError(f"cache file changed or missing: {identifier}")
                if input_hash != state["images"][identifier].get("source_sha256"):
                    raise ValueError(f"source MRI/DICOM series changed: {identifier}")
                continue
            if destination.exists():
                raise ValueError(f"untracked token file: {identifier}")
            with tempfile.TemporaryDirectory(prefix="aibl-series-") as temporary:
                volume_path = convert_dicom(source, Path(temporary)) if source.is_dir() else source
                if not volume_path.name.lower().endswith((".nii", ".nii.gz")):
                    raise ValueError("supply NIfTI volumes or single-series DICOM directories; affine is required")
                sample = augment(preprocess({"image": str(volume_path)}))
                values = sample["image"].as_tensor() if hasattr(sample["image"], "as_tensor") else sample["image"]
                if tuple(values.shape) != (1, *shape) or not torch.isfinite(values).all():
                    raise ValueError(f"unexpected preprocessed volume for {identifier}")
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                tokens = spatial_tokens(encoder(values.unsqueeze(0).float().to(device)))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                array = tokens.float().cpu().numpy().astype(args.storage_dtype)
                if not np.isfinite(array).all():
                    raise ValueError("token overflow in selected storage dtype; use float32")
                with tempfile.NamedTemporaryFile(dir=args.output, suffix=".tmp", delete=False) as stream:
                    temp_path = Path(stream.name)
                    try:
                        np.save(stream, array, allow_pickle=False)
                        stream.close()
                        os.replace(temp_path, destination)
                    finally:
                        stream.close()
                        temp_path.unlink(missing_ok=True)
                state["images"][identifier] = {"shape": list(array.shape), "sha256": digest(destination),
                                               "source_sha256": input_hash, "encoder_seconds": elapsed}
                atomic_json(manifest_path, state)
                print(f"{identifier}: {array.shape} tokens, encoder {elapsed:.3f}s", flush=True)
    state["finalized"] = True
    atomic_json(manifest_path, state)
    print(f"Exported {len(state['images'])} Neuro-JEPA token arrays")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        export_tokens(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
