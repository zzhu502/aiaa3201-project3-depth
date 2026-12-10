"""Inspect one NYU development sample with local UniDepthV2 weights.

Model loading and inference require --execute.
This is a functional check, not a formal performance benchmark.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches
import time


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "environment" / "unidepth-checkpoint.json"
REFERENCE_PATH = ROOT / "outputs" / "nyu" / "data_check" / "sample_info.json"
OUT = ROOT / "outputs" / "nyu" / "unidepth_v2_vits14" / "sample_check"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Allow model loading and one GPU inference call.",
    )
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Model loading requires --execute.")
        print("No model was imported or loaded; no output files were written.")
        return

    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")

    require_runtime()

    # Keep Hugging Face access offline for this process.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    manifest = read_json(MANIFEST_PATH)
    repo = ROOT / manifest["source_code"]["local_directory"]
    checkpoint = ROOT / manifest["checkpoint"]["local_directory"]

    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if commit != manifest["source_code"]["commit"]:
        raise RuntimeError("UniDepth source commit differs from the record.")

    subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"],
        check=True,
    )

    checkpoint_hashes = {}
    for item in manifest["checkpoint"]["files"]:
        path = checkpoint / item["name"]
        digest = sha256_file(path)
        if path.stat().st_size != item["bytes"] or digest != item["sha256"]:
            raise RuntimeError(f"Checkpoint verification failed: {item['name']}")
        checkpoint_hashes[item["name"]] = digest

    config = read_json(checkpoint / "config.json")
    encoder = config["model"]["pixel_encoder"]
    if (
        config["model"]["name"] != "UniDepthV2"
        or encoder["name"] != "dinov2_vits14"
        or encoder["pretrained"] is not None
    ):
        raise RuntimeError("Unexpected model or backbone initialization config.")

    print("Source commit and local checkpoint files: PASS")

    import h5py
    import numpy as np

    from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample
    from nyu_metrics import evaluate_nyu_depth

    reference = read_json(REFERENCE_PATH)
    if sha256_file(SPLIT_PATH) != reference["split_file_sha256"]:
        raise RuntimeError("NYU split file differs from the checked source.")

    splits = load_nyu_splits()
    index = int(splits["development"][0])
    if index != reference["python_index"]:
        raise RuntimeError("Development sample differs from the reference.")

    with h5py.File(DATA_PATH, "r") as dataset:
        rgb, gt = read_nyu_sample(dataset, index)

    sample_hashes = {}
    for name, array in (("rgb", rgb), ("depth", gt)):
        digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
        if digest != reference[f"{name}_array_sha256"]:
            raise RuntimeError(f"{name} differs from the checked sample.")
        sample_hashes[name] = digest

    print(f"Development sample: Python {index} / MATLAB {index + 1}")
    print("RGB and GT array hashes: PASS")

    import inspect
    import torch
    from unidepth.models import UniDepthV2

    expected_module = (
        repo / "unidepth" / "models" / "unidepthv2" / "unidepthv2.py"
    )
    if Path(inspect.getfile(UniDepthV2)).resolve() != expected_module.resolve():
        raise RuntimeError("UniDepthV2 was imported from an unexpected source.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; stop without CPU inference.")

    device = torch.device("cuda:0")
    model = UniDepthV2.from_pretrained(
        str(checkpoint),
        config=config,
        local_files_only=True,
        map_location="cpu",
        strict=True,
    )
    model = model.eval().to(device)

    print("Strict local weight loading: PASS")
    print("Training mode:", model.training)
    print("Model device:", next(model.parameters()).device)
    print("Parameter dtype:", next(model.parameters()).dtype)

    # infer() performs scaling to [0, 1] and ImageNet normalization.
    # Keep the original RGB values here.
    rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

    network_inputs = []

    def record_encoder_input(module, inputs):
        tensor = inputs[0]
        network_inputs.append({
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "cuda_autocast_enabled": bool(torch.is_autocast_enabled()),
            "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
        })

    hook = model.pixel_encoder.register_forward_pre_hook(record_encoder_input)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    try:
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.infer(rgb_tensor)
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    finally:
        hook.remove()

    depth_tensor = outputs["depth"]
    if tuple(depth_tensor.shape) != (1, 1, 480, 640):
        raise RuntimeError(
            f"Unexpected depth shape: {tuple(depth_tensor.shape)}"
        )

    prediction = depth_tensor[0, 0].detach().float().cpu().numpy().copy()

    if not np.isfinite(prediction).all():
        raise RuntimeError("Prediction contains NaN or Inf.")

    if float(prediction.max()) <= float(prediction.min()):
        raise RuntimeError("Prediction is constant; inspect before proceeding.")

    if len(network_inputs) != 1:
        raise RuntimeError(f"Unexpected encoder call count: {len(network_inputs)}")

    metrics = evaluate_nyu_depth(prediction, gt)

    print("Network input:", network_inputs[0])
    print("Prediction shape / dtype:", prediction.shape, prediction.dtype)
    print(
        "Raw depth min / median / max (m):",
        float(prediction.min()),
        float(np.median(prediction)),
        float(prediction.max()),
    )
    print("Nonpositive prediction pixels:", int((prediction <= 0).sum()))
    print("Development sample metrics:", json.dumps(metrics))
    print(f"Single infer call: {elapsed_ms:.2f} ms (no warm-up; not a benchmark)")
    print(f"PyTorch peak allocated: {peak_allocated / 2**20:.2f} MiB")
    print(f"PyTorch peak reserved: {peak_reserved / 2**20:.2f} MiB")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")

    valid_gt = np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    axes[1].imshow(
        np.ma.masked_where(~valid_gt, gt),
        cmap="viridis", vmin=0.0, vmax=10.0,
    )
    axes[1].set_title("GT depth (m)")

    image = axes[2].imshow(
        prediction, cmap="viridis", vmin=0.0, vmax=10.0,
    )
    axes[2].set_title("UniDepthV2 depth (m)")

    for axis in axes:
        axis.add_patch(Rectangle(
            (40.5, 44.5), 560, 426,
            fill=False, edgecolor="red", linewidth=0.8,
        ))
        axis.axis("off")

    fig.colorbar(image, ax=list(axes[1:]), label="Depth (m)")
    fig.suptitle(
        f"NYU development sample {index} | red box: evaluation crop"
    )

    source_paths = {
        **runtime_source_paths(),
        "entry": Path(__file__),
        "data_loader": ROOT / "scripts" / "nyu_data.py",
        "metrics": ROOT / "scripts" / "nyu_metrics.py",
        "checkpoint_manifest": MANIFEST_PATH,
        "split": SPLIT_PATH,
        "sample_reference": REFERENCE_PATH,
    }

    info = {
        "purpose": "one_development_sample_functional_check",
        "paths_relative_to": "project_root",
        "split": "development",
        "python_index": index,
        "matlab_index": index + 1,
        "data_file": DATA_PATH.relative_to(ROOT).as_posix(),
        "source_commit": commit,
        "checkpoint_revision": manifest["checkpoint"]["revision"],
        "checkpoint_directory": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_hashes,
        "source_files": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(path),
            }
            for name, path in source_paths.items()
        },
        "sample_array_sha256": sample_hashes,
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
        "model_variant": "UniDepthV2 ViT-S",
        "strict_weight_loading": True,
        "rgb_only": True,
        "resolution_policy": "official default; resolution_level not set",
        "network_inputs": network_inputs,
        "precision": "official infer CUDA FP16 autocast",
        "parameter_dtype": str(next(model.parameters()).dtype),
        "prediction_shape": list(prediction.shape),
        "prediction_dtype": str(prediction.dtype),
        "depth_unit": "m",
        "prediction_min_m": float(prediction.min()),
        "prediction_median_m": float(np.median(prediction)),
        "prediction_max_m": float(prediction.max()),
        "nonpositive_prediction_pixels": int((prediction <= 0).sum()),
        "evaluation_protocol": "nyu_course_raw_metric",
        "evaluation_crop_yx": [45, 471, 41, 601],
        "gt_valid_range_m": [0.001, 10.0],
        "gt_range_endpoints": "exclusive",
        "prediction_clip_range_m": [0.001, 10.0],
        "scale_alignment": False,
        "metrics": metrics,
        "warmup_calls": 0,
        "measured_calls": 1,
        "single_infer_ms": elapsed_ms,
        "timing_is_benchmark": False,
        "timing_scope": "infer call with CUDA synchronization; excludes output CPU copy",
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "display_range_m": [0.0, 10.0],
        "visual_inspection": "pending",
    }

    # Recheck the destination through exclusive directory creation.
    # A partially written directory is retained if saving fails.
    OUT.mkdir(parents=True, exist_ok=False)
    try:
        with (OUT / "prediction.npy").open("xb") as file:
            np.save(file, prediction, allow_pickle=False)

        fig.savefig(OUT / "preview.png", dpi=160)

        info["artifacts"] = {
            name: {"sha256": sha256_file(OUT / name)}
            for name in ("prediction.npy", "preview.png")
        }
        with (OUT / "sample_info.json").open("x", encoding="utf-8") as file:
            json.dump(info, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
    finally:
        plt.close(fig)

    print("Single-sample inference and saving: PASS")
    print("Visual inspection is still required.")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
