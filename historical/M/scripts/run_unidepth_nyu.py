"""Run a small check or a full NYU development/test baseline.

Without --execute, no model/data libraries are imported and no files are written.
A valid summary.json with status=complete marks a completed run.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches
import time

from inspect_unidepth_sample import (
    ROOT,
    MANIFEST_PATH,
    read_json,
    sha256_file,
)


WARMUP_CALLS = 3
SPLIT_SHA256 = (
    "6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee"
)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def array_sha256(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def save_preview(path, rgb, gt, prediction, index):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5), layout="constrained"
    )
    try:
        axes[0].imshow(rgb)
        axes[0].set_title("RGB")

        valid_gt = np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
        axes[1].imshow(
            np.ma.masked_where(~valid_gt, gt),
            cmap="viridis", vmin=0.0, vmax=10.0,
        )
        axes[1].set_title("GT depth (m)")

        image = axes[2].imshow(
            prediction, cmap="viridis", vmin=0.0, vmax=10.0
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
            f"NYU Python index {index} | red box: evaluation crop"
        )
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("smoke", "development", "test"),
        default="smoke",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Add --execute to allow model loading.")
        print("No data/model libraries imported; no output files written.")
        return

    split_name = "test" if args.mode == "test" else "development"
    folder_name = {
        "smoke": "batch_check",
        "development": "development_baseline",
        "test": "test_baseline",
    }[args.mode]
    out = ROOT / "outputs" / "nyu" / "unidepth_v2_vits14" / folder_name

    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")

    require_runtime()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    manifest = read_json(MANIFEST_PATH)
    repo = ROOT / manifest["source_code"]["local_directory"]
    checkpoint = ROOT / manifest["checkpoint"]["local_directory"]

    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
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
            raise RuntimeError(f"Checkpoint mismatch: {item['name']}")
        checkpoint_hashes[item["name"]] = digest

    config = read_json(checkpoint / "config.json")
    encoder = config["model"]["pixel_encoder"]
    if (
        config["model"]["name"] != "UniDepthV2"
        or encoder["name"] != "dinov2_vits14"
        or encoder["pretrained"] is not None
    ):
        raise RuntimeError("Unexpected model configuration.")

    import h5py
    import numpy as np
    import torch
    from unidepth.models import UniDepthV2

    from nyu_data import (
        DATA_PATH,
        SPLIT_PATH,
        load_nyu_splits,
        read_nyu_sample,
    )
    import nyu_metrics

    if sha256_file(SPLIT_PATH) != SPLIT_SHA256:
        raise RuntimeError("NYU split file differs from the verified source.")

    splits = load_nyu_splits()
    selected = splits[split_name]
    if args.mode == "smoke":
        selected = selected[:3]
    indices = [int(index) for index in selected]
    expected_count = {
        "smoke": 3,
        "development": 795,
        "test": 654,
    }[args.mode]
    if len(indices) != expected_count:
        raise RuntimeError("Unexpected selected image count.")

    expected_module = (
        repo / "unidepth" / "models" / "unidepthv2" / "unidepthv2.py"
    )
    if Path(inspect.getfile(UniDepthV2)).resolve() != expected_module.resolve():
        raise RuntimeError("UniDepthV2 imported from an unexpected source.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback.")

    source_paths = {
        **runtime_source_paths(),
        "entry": Path(__file__).resolve(),
        "shared_helpers": ROOT / "scripts" / "inspect_unidepth_sample.py",
        "data_loader": ROOT / "scripts" / "nyu_data.py",
        "metrics": ROOT / "scripts" / "nyu_metrics.py",
        "checkpoint_manifest": MANIFEST_PATH,
        "split": SPLIT_PATH,
    }
    source_files = {
        name: {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(path),
        }
        for name, path in source_paths.items()
    }

    device = torch.device("cuda:0")
    model = UniDepthV2.from_pretrained(
        str(checkpoint),
        config=config,
        local_files_only=True,
        map_location="cpu",
        strict=True,
    )
    model = model.eval().to(device)
    print("Strict local weight loading: PASS", flush=True)

    network_inputs = []

    def record_encoder_input(module, inputs):
        tensor = inputs[0]
        network_inputs.append({
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "cuda_autocast_enabled": bool(torch.is_autocast_enabled()),
            "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
        })

    def infer_one(rgb):
        # Keep uint8 RGB values in [0, 255]; infer handles normalization.
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        network_inputs.clear()

        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.infer(tensor)
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        depth = outputs["depth"]
        if tuple(depth.shape) != (1, 1, 480, 640):
            raise RuntimeError(f"Unexpected depth shape: {tuple(depth.shape)}")
        prediction = depth[0, 0].detach().float().cpu().numpy().copy()

        # Release all GPU outputs before the next image.
        del depth, outputs, tensor

        if not np.isfinite(prediction).all():
            raise RuntimeError("Prediction contains NaN or Inf.")
        if float(prediction.max()) <= float(prediction.min()):
            raise RuntimeError("Prediction is constant.")
        if len(network_inputs) != 1:
            raise RuntimeError("Unexpected encoder call count.")

        observed = dict(network_inputs[0])
        if (
            not observed["cuda_autocast_enabled"]
            or observed["cuda_autocast_dtype"] != "torch.float16"
        ):
            raise RuntimeError("Unexpected autocast configuration.")
        return prediction, elapsed_ms, observed

    hook = model.pixel_encoder.register_forward_pre_hook(record_encoder_input)
    rows = []
    warmup_index = int(splits["development"][0])
    preview_positions = (
        set(range(len(indices)))
        if args.mode == "smoke"
        else {0, len(indices) // 2, len(indices) - 1}
    )

    try:
        with h5py.File(DATA_PATH, "r") as dataset:
            warm_rgb, _ = read_nyu_sample(dataset, warmup_index)
            expected_input = None

            for _ in range(WARMUP_CALLS):
                warm_prediction, _, observed = infer_one(warm_rgb)
                if expected_input is not None and observed != expected_input:
                    raise RuntimeError("Network input changed during warm-up.")
                expected_input = observed
                del warm_prediction

            print(f"Warm-up: {WARMUP_CALLS} calls; predictions discarded.")
            print("Network input:", expected_input, flush=True)

            # Exclusive creation also guards against a concurrent run.
            out.mkdir(parents=True, exist_ok=False)
            (out / "predictions").mkdir()
            (out / "previews").mkdir()

            crop_y, crop_x = nyu_metrics.EVAL_CROP
            info = {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": {
                    "smoke": "development_batch_functional_check",
                    "development": "nyu_development_baseline_for_calibration",
                    "test": "nyu_test_baseline",
                }[args.mode],
                "completion_record": "summary.json",
                "paths_relative_to": "project_root",
                "mode": args.mode,
                "split": split_name,
                "python_indices": indices,
                "expected_images": expected_count,
                "data_file": DATA_PATH.relative_to(ROOT).as_posix(),
                "data_file_bytes": DATA_PATH.stat().st_size,
                "source_commit": commit,
                "checkpoint_revision": manifest["checkpoint"]["revision"],
                "checkpoint_sha256": checkpoint_hashes,
                "source_files": source_files,
                "model_variant": "UniDepthV2 ViT-S",
                "strict_weight_loading": True,
                "rgb_only": True,
                "batch_size": 1,
                "resolution_policy": "official default",
                "network_input": expected_input,
                "parameter_dtype": str(next(model.parameters()).dtype),
                "precision": "official infer CUDA FP16 autocast",
                "prediction_shape": [480, 640],
                "prediction_dtype": "float32",
                "depth_unit": "m",
                "saved_predictions": "raw, unclipped, no scale alignment",
                "evaluation": {
                    "crop_yx": [
                        crop_y.start, crop_y.stop, crop_x.start, crop_x.stop
                    ],
                    "gt_range_m": [
                        nyu_metrics.MIN_DEPTH_M, nyu_metrics.MAX_DEPTH_M
                    ],
                    "gt_endpoints": "exclusive",
                    "prediction_clip_range_m": [
                        nyu_metrics.MIN_DEPTH_M, nyu_metrics.MAX_DEPTH_M
                    ],
                    "mask": "ground truth only",
                    "delta1_threshold": nyu_metrics.DELTA1_THRESHOLD,
                    "scale_alignment": False,
                },
                "warmup_calls": WARMUP_CALLS,
                "warmup_python_index": warmup_index,
                "warmup_predictions_reused": False,
                "timing_scope": (
                    "infer with CUDA synchronization; excludes output CPU "
                    "copy, data loading, metrics, hashing and file saving"
                ),
                "timing_note": "one measured pass; not repeated benchmarking",
                "preview_python_indices": [
                    indices[position] for position in sorted(preview_positions)
                ],
                "preview_range_m": [0.0, 10.0],
                "gpu": torch.cuda.get_device_name(device),
                "python_version": sys.version.split()[0],
                "torch_version": str(torch.__version__),
                "numpy_version": np.__version__,
                "h5py_version": h5py.__version__,
                "cuda_runtime": torch.version.cuda,
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cuda_matmul_allow_tf32": bool(
                    torch.backends.cuda.matmul.allow_tf32
                ),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            }
            write_json(out / "run_info.json", info)

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            with (out / "per_image_metrics.csv").open(
                "x", newline="", encoding="utf-8"
            ) as file:
                writer = None
                for position, index in enumerate(indices):
                    rgb, gt = read_nyu_sample(dataset, index)
                    prediction, elapsed_ms, observed = infer_one(rgb)
                    if observed != expected_input:
                        raise RuntimeError(
                            f"Network input configuration changed: index {index}"
                        )

                    metrics = nyu_metrics.evaluate_nyu_depth(prediction, gt)
                    prediction_path = (
                        out / "predictions" / f"{index:06d}.npy"
                    )
                    with prediction_path.open("xb") as prediction_file:
                        np.save(prediction_file, prediction, allow_pickle=False)

                    saved = np.load(prediction_path, allow_pickle=False)
                    if (
                        saved.dtype != prediction.dtype
                        or not np.array_equal(saved, prediction)
                    ):
                        raise RuntimeError(f"Prediction readback failed: {index}")
                    del saved

                    preview_file = ""
                    preview_sha256 = ""
                    if position in preview_positions:
                        preview_path = out / "previews" / f"{index:06d}.png"
                        save_preview(preview_path, rgb, gt, prediction, index)
                        preview_file = preview_path.relative_to(out).as_posix()
                        preview_sha256 = sha256_file(preview_path)

                    row = {
                        "split_position": position,
                        "python_index": index,
                        "matlab_index": index + 1,
                        "rgb_array_sha256": array_sha256(rgb),
                        "gt_array_sha256": array_sha256(gt),
                        "prediction_file": prediction_path.relative_to(out).as_posix(),
                        "prediction_sha256": sha256_file(prediction_path),
                        "preview_file": preview_file,
                        "preview_sha256": preview_sha256,
                        "prediction_min_m": float(prediction.min()),
                        "prediction_max_m": float(prediction.max()),
                        "nonpositive_prediction_pixels": int(
                            (prediction <= 0).sum()
                        ),
                        **metrics,
                        "infer_ms": elapsed_ms,
                    }
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    rows.append(row)

                    if (
                        args.mode == "smoke"
                        or (position + 1) % 25 == 0
                        or position + 1 == len(indices)
                    ):
                        print(
                            f"{position + 1}/{len(indices)} | index={index} | "
                            f"AbsRel={metrics['abs_rel']:.6f} | "
                            f"infer={elapsed_ms:.2f} ms",
                            flush=True,
                        )
    finally:
        hook.remove()

    if [row["python_index"] for row in rows] != indices:
        raise RuntimeError("Completed indices do not match the selected order.")

    for name, record in source_files.items():
        if sha256_file(ROOT / record["path"]) != record["sha256"]:
            raise RuntimeError(f"Recorded source file changed during run: {name}")

    count = len(rows)
    mean_metrics = {
        key: math.fsum(row[key] for row in rows) / count
        for key in ("abs_rel", "rmse_m", "delta1")
    }
    total_infer_ms = math.fsum(row["infer_ms"] for row in rows)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    summary = {
        "status": "complete",
        "mode": args.mode,
        "split": split_name,
        "expected_images": expected_count,
        "completed_images": count,
        "python_indices": indices,
        "full_654_test_set": args.mode == "test" and count == 654,
        "aggregation": "equal-weight arithmetic mean of per-image metrics",
        "mean_per_image_metrics": mean_metrics,
        "warmup_calls": WARMUP_CALLS,
        "measured_calls": count,
        "total_infer_ms": total_infer_ms,
        "mean_infer_ms": total_infer_ms / count,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "memory_note": (
            "PyTorch process statistics after warm-up; "
            "reserved memory may include warm-up cache"
        ),
        "all_prediction_readbacks_passed": True,
        "recorded_source_files_unchanged": True,
        "visual_inspection": "pending",
        "artifacts_sha256": {
            name: sha256_file(out / name)
            for name in ("run_info.json", "per_image_metrics.csv")
        },
    }
    write_json(out / "summary.json", summary)

    print("Completed images:", count)
    print("Mean per-image metrics:", json.dumps(mean_metrics))
    print(f"Mean infer time: {total_infer_ms / count:.2f} ms")
    print(f"Peak allocated: {peak_allocated / 2**20:.2f} MiB")
    print(f"Peak reserved: {peak_reserved / 2**20:.2f} MiB")
    print("Batch inference, prediction readback and aggregation: PASS")
    print("Visual inspection is still required.")
    print("Saved to:", out)


if __name__ == "__main__":
    main()
