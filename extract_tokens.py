"""Export frozen Brain FM patch tokens from model-prepared 3D AIBL volumes."""

import argparse
import csv
import os
from pathlib import Path
import tempfile

from aibl_cohort import IMAGE_ID


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_id", "path"]:
            raise ValueError("manifest header must be image_id,path")
        rows = {}
        for row in reader:
            image_id = row["image_id"]
            if None in row or not image_id or not IMAGE_ID.fullmatch(image_id) or not row["path"]:
                raise ValueError(f"manifest line {reader.line_num}: invalid image_id or volume path")
            if image_id in rows:
                raise ValueError(f"manifest line {reader.line_num}: duplicate image_id")
            rows[image_id] = path.parent / row["path"]
    if not rows:
        raise ValueError("manifest contains no volumes")
    return rows


def export_tokens(args):
    import numpy as np
    import torch

    volumes = read_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"{image_id}.npy").exists() for image_id in volumes):
        raise ValueError("a listed image already has tokens; use a new output or a manifest of remaining images")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    encoder = torch.jit.load(str(args.encoder), map_location=device).eval()
    with torch.inference_mode():
        for image_id, path in volumes.items():
            if path.suffix.lower() == ".npy":
                volume = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
            elif path.name.lower().endswith((".nii", ".nii.gz")):
                import nibabel

                volume = nibabel.load(path).get_fdata(dtype=np.float32)
            else:
                raise ValueError(f"{path}: expected a prepared NIfTI or NumPy volume")
            if tuple(volume.shape) != tuple(args.shape) or not np.isfinite(volume).all():
                raise ValueError(f"{path}: expected a finite 3D volume of shape {tuple(args.shape)}")
            tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None].to(device)
            output = encoder(tensor)
            if not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[0] != 1:
                raise ValueError("the encoder must return one [batch, tokens, width] tensor")
            tokens = output[0].float().cpu().numpy()
            if min(tokens.shape) == 0 or not np.isfinite(tokens).all():
                raise ValueError(f"{image_id}: empty or non-finite Brain FM tokens")
            destination = args.output / f"{image_id}.npy"
            with tempfile.NamedTemporaryFile(dir=args.output, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.save(stream, tokens, allow_pickle=False)
                    stream.close()
                    os.replace(temporary, destination)
                finally:
                    if temporary.exists():
                        stream.close()
                        temporary.unlink()
    print(f"Exported {len(volumes)} token arrays to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True, help="local TorchScript encoder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", type=int, nargs=3, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        if min(args.shape) < 1:
            raise ValueError("volume dimensions must be positive")
        export_tokens(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
