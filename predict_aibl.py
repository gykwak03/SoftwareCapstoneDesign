"""Run complete Neuro-JEPA + decision-head inference and measure combined GPU usage."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from aibl_cohort import CANONICAL, OPTION_IDS
from scripts.schema import AIBL_VERSION, QUESTION_IDS, schema_hash, options
from extract_tokens import (DEFAULT_CHECKPOINT, PREPROCESS_VERSION, read_manifest, load_neurojepa,
                            build_preprocess, convert_dicom, digest, implementation_fingerprint)

def predict(args):
    import torch
    from decision_head import AIBLDecisionModel, AIBLLinearDiagnosisModel, LEGACY_SCORING, NeuroJepaDecisionModel
    if args.output.exists() or args.output.with_suffix(".runtime.json").exists():
        raise ValueError("prediction output exists; choose a new file")
    artifact = torch.load(args.head, map_location="cpu", weights_only=True)
    head_format = artifact.get("format")
    if head_format not in ("aibl-joint-schema-head-v1", "aibl-linear-diagnosis-v1") or artifact.get("label_schema") != AIBL_VERSION:
        raise ValueError("incompatible AIBL head checkpoint")
    question_ids = artifact.get("trained_questions", list(QUESTION_IDS))
    if question_ids not in (list(QUESTION_IDS), ["diagnosis"]):
        raise ValueError("invalid trained questions in the AIBL head checkpoint")
    encoder_info = artifact.get("encoder", {})
    if encoder_info.get("encoder_kind") != "neuro-jepa":
        raise ValueError("head was not trained on verified Neuro-JEPA features")
    if (encoder_info.get("checkpoint_sha256") != digest(args.checkpoint / "model.safetensors") or
            encoder_info.get("config_sha256") != digest(args.checkpoint / "config.json")):
        raise ValueError("Neuro-JEPA weights/config differ from the head's training cache")
    if (encoder_info.get("preprocess_version") != PREPROCESS_VERSION or
            encoder_info.get("neurojepa_source_sha256") != implementation_fingerprint()):
        raise ValueError("Neuro-JEPA implementation/preprocessing differ from the head's training cache")
    temperatures = artifact["temperatures"]
    if any(not 0 < temperatures.get(key, 0) < float("inf") for key in question_ids):
        raise ValueError("invalid calibration temperatures")
    config = dict(artifact["head_config"])
    if head_format == "aibl-linear-diagnosis-v1":
        if (question_ids != ["diagnosis"] or artifact.get("diagnosis_option_ids") != list(OPTION_IDS["diagnosis"])
                or config.get("num_classes") != len(OPTION_IDS["diagnosis"])):
            raise ValueError("linear diagnosis checkpoint differs from canonical diagnosis labels")
        head = AIBLLinearDiagnosisModel(**config)
    else:
        schema = artifact["schema"]
        if schema.get("schema_hash") != schema_hash(CANONICAL) or schema.get("questions") != list(QUESTION_IDS):
            raise ValueError("head schema differs from the current five questions")
        if schema.get("option_ids") != [list(OPTION_IDS[key]) for key in QUESTION_IDS]:
            raise ValueError("head option order differs from canonical labels")
        # V1 checkpoints saved before scoring was recorded used the residual-only tanh gate.
        config.setdefault("scoring_mode", LEGACY_SCORING)
        input_width = config.pop("input_width")
        if config.pop("text_width") != schema["question_vectors"].shape[1]:
            raise ValueError("inconsistent text embedding width")
        head = AIBLDecisionModel(input_width, schema, **config)
    head.load_state_dict(artifact["state_dict"], strict=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    pipeline = NeuroJepaDecisionModel(load_neurojepa(args.checkpoint, device), head.to(device)).eval()
    preprocess, augment, shape = build_preprocess(args.checkpoint)
    volumes = list(read_manifest(args.manifest).items())
    if args.limit is not None:
        volumes = volumes[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_preprocess, total_model = 0., 0.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        temporary_output = Path(stream.name)
        try:
            with torch.inference_mode():
                for index, (identifier, path) in enumerate(volumes):
                    started = time.perf_counter()
                    with tempfile.TemporaryDirectory(prefix="aibl-predict-series-") as temporary:
                        source = convert_dicom(path, Path(temporary), image_id=identifier) if path.is_dir() else path
                        if not source.name.lower().endswith((".nii", ".nii.gz")):
                            raise ValueError("prediction requires NIfTI or a DICOM series")
                        sample = augment(preprocess({"image": str(source)}))["image"]
                        sample = sample.as_tensor() if hasattr(sample, "as_tensor") else sample
                        if tuple(sample.shape) != (1, *shape) or not torch.isfinite(sample).all():
                            raise ValueError("invalid prepared MRI")
                        volume = sample.unsqueeze(0).float().to(device)
                    preprocess_seconds = time.perf_counter() - started
                    if index == 0:
                        for _ in range(args.warmup):
                            pipeline(volume)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                            torch.cuda.reset_peak_memory_stats(device)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    logits = pipeline(volume)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    model_seconds = time.perf_counter() - started
                    answers = {}
                    for key in question_ids:
                        probability = torch.softmax(logits[key].float() / temperatures[key], dim=-1)[0].cpu()
                        option_index = int(probability.argmax())
                        identifier_value = OPTION_IDS[key][option_index]
                        kind = CANONICAL[key]["type"]
                        value = identifier_value == "true" if kind == "noul" else int(identifier_value) if kind == "score" else identifier_value
                        answers[key] = {"value": value, "description": options(CANONICAL[key])[option_index][1],
                                        "probabilities": dict(zip(OPTION_IDS[key], probability.tolist()))}
                    stream.write(json.dumps({"image_id": identifier, "answers": answers,
                                             "preprocess_seconds": preprocess_seconds,
                                             "encoder_and_head_seconds": model_seconds}, allow_nan=False) + "\n")
                    total_preprocess += preprocess_seconds
                    total_model += model_seconds
            stream.close()
            if os.name == "nt":
                temporary_output.rename(args.output)
            else:
                os.link(temporary_output, args.output)
        finally:
            stream.close()
            temporary_output.unlink(missing_ok=True)
    runtime = {"scans": len(volumes), "device": str(device), "warmup_passes": args.warmup,
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               "device_total_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
               "head_sha256": digest(args.head), "encoder_checkpoint_sha256": encoder_info["checkpoint_sha256"],
               "scoring_mode": config.get("scoring_mode"), "trained_questions": question_ids,
               "preprocess_seconds": total_preprocess, "encoder_and_head_seconds": total_model,
               "encoder_and_head_ms_per_scan": total_model * 1000 / len(volumes),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
               "includes_mri_encoding": True, "batch_size": 1}
    args.output.with_suffix(".runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(runtime))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.warmup < 0 or (args.limit is not None and args.limit < 1):
            raise ValueError("invalid warmup/limit")
        predict(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
