"""Run the DA-V2 Small frame-wise baseline on a verified video clip."""

from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time

import cv2
import numpy as np
import torch


from scripts.shared.files import ROOT, sha256_file
from scripts.shared.video import (
    CLIPS, INPUT_SIZE, MAX_FRAMES, MAX_RES, PROTOCOL, VIDEO_DIR, package_version, read_clip, save_predictions,
)

REPO = ROOT / "third_party" / "Depth-Anything-V2"
CHECKPOINT = REPO / "checkpoints" / "depth_anything_v2_vits.pth"
CHECKPOINT_SHA256 = (
    "715fade13be8f229f8a70cc02066f656f"
    "2423a59effd0579197bbf57860e1378"
)


def main():
    parser = argparse.ArgumentParser(
        description="DA-V2 Small: independent frame-wise relative depth."
    )
    parser.add_argument(
        "--clip", choices=tuple(CLIPS), default="davis_rollercoaster"
    )
    args = parser.parse_args()
    expected = CLIPS[args.clip]
    video = VIDEO_DIR / f"{args.clip}.mp4"
    out = ROOT / "outputs" / "video" / args.clip / "da_v2" / "baseline"

    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; stop before inference.")

    video_hash = sha256_file(video)
    checkpoint_hash = sha256_file(CHECKPOINT)
    if video_hash != expected["sha256"]:
        raise ValueError("Video SHA256 differs from the verified source.")
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 differs from the verified source.")

    source_records = json.loads(
        (ROOT / "environment" / "upstream-sources.json").read_text(
            encoding="utf-8-sig"
        )
    )
    upstream = next(
        item for item in source_records
        if item["name"] == "Depth-Anything-V2"
    )
    provenance = {
        "script_sha256": sha256_file(Path(__file__)),
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256_file(PROTOCOL),
        "upstream_source_record": upstream,
        "model_code_sha256": {
            path.relative_to(REPO).as_posix(): sha256_file(path)
            for path in sorted((REPO / "depth_anything_v2").rglob("*.py"))
        },
    }

    frames_bgr, source_info = read_clip(video, expected)
    frame_count, height, width, _ = frames_bgr.shape
    rgb_hashes = [
        hashlib.sha256(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()
        ).hexdigest()
        for frame in frames_bgr
    ]

    sys.path.insert(0, str(REPO))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(
        encoder="vits", features=64, out_channels=[48, 96, 192, 384]
    )
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.eval().requires_grad_(False).to("cuda")

    print("Source video and checkpoint hashes: PASS")
    print("Clip:", args.clip)
    print("Selected frames / source FPS:", frame_count, source_info["source_fps"])
    print("Working frames (T, H, W, C):", list(frames_bgr.shape))
    print("Precision: FP32; autocast disabled")

    depths = np.empty((frame_count, height, width), dtype=np.float32)
    call_times_ms = []
    frame_stats = []

    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        # Inspect official preprocessing outside the timed region.
        probe, _ = model.image2tensor(frames_bgr[0], INPUT_SIZE)
        network_shape = list(probe.shape)
        del probe
        print("Network input (N, C, H, W):", network_shape)

        print("Warm-up: frame 0, not timed and not reused.", flush=True)
        warmup = model.infer_image(frames_bgr[0], input_size=INPUT_SIZE)
        if warmup.shape != (height, width) or not np.isfinite(warmup).all():
            raise ValueError("Warm-up output failed shape or finite-value checks.")
        del warmup
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Every selected frame is inferred independently, starting again at 0.
        for index, frame_bgr in enumerate(frames_bgr):
            torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = model.infer_image(frame_bgr, input_size=INPUT_SIZE)
            torch.cuda.synchronize()
            call_times_ms.append((time.perf_counter() - started) * 1000)

            # Validation, CPU storage and progress messages are not timed.
            prediction = np.asarray(prediction, dtype=np.float32)
            if prediction.shape != (height, width):
                raise ValueError(f"Unexpected output shape at frame {index}.")
            if not np.isfinite(prediction).all():
                raise ValueError(f"Nonfinite prediction at frame {index}.")
            low, high = float(prediction.min()), float(prediction.max())
            if high <= low:
                raise ValueError(f"Constant prediction at frame {index}.")

            depths[index] = prediction
            frame_stats.append({
                "frame_index_python": index,
                "min": low,
                "median": float(np.median(prediction)),
                "max": high,
                "zero_pct": float(
                    np.count_nonzero(prediction == 0) / prediction.size * 100
                ),
            })
            if (index + 1) % 10 == 0 or index + 1 == frame_count:
                print(f"Inferred {index + 1}/{frame_count}", flush=True)

    peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
    total_call_ms = float(sum(call_times_ms))
    mean_ms = total_call_ms / frame_count
    vmin, vmax = float(depths.min()), float(depths.max())
    gpu = torch.cuda.get_device_properties(0)

    info = {
        "purpose": "formal_framewise_relative_depth_baseline",
        "paths_relative_to": "project root",
        "clip": args.clip,
        "video": video.relative_to(ROOT).as_posix(),
        "video_sha256": video_hash,
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        **provenance,
        **source_info,
        "max_frames": MAX_FRAMES,
        "frame_indices_python": list(range(frame_count)),
        "frame_selection": "consecutive source frames from index 0; no resampling",
        "working_shape_thwc": list(frames_bgr.shape),
        "working_rgb_sha256": rgb_hashes,
        "model": "Depth Anything V2 Small",
        "encoder": "vits",
        "precision": "FP32; autocast disabled",
        "independent_frame_inference": True,
        "max_res": MAX_RES,
        "input_size": INPUT_SIZE,
        "network_tensor_shape_nchw": network_shape,
        "network_shape_source": "official image2tensor probe; all frame sizes identical",
        "external_resize": "OpenCV INTER_AREA; aspect ratio preserved",
        "prediction_shape_thw": list(depths.shape),
        "prediction_dtype": str(depths.dtype),
        "depth_unit": "relative; no meters or ground-truth alignment",
        "finite_pixels": int(np.isfinite(depths).sum()),
        "total_pixels": int(depths.size),
        "negative_pixels": int(np.count_nonzero(depths < 0)),
        "frame_stats": frame_stats,
        "visualization": {
            "status": "range recorded; rendering is a separate step",
            "scope": "fixed over the full selected clip",
            "cmap": "inferno", "vmin": vmin, "vmax": vmax,
        },
        "warmup": {"calls": 1, "frame_index_python": 0, "prediction_discarded": True},
        "measured_calls": len(call_times_ms),
        "per_frame_call_ms": call_times_ms,
        "total_inference_call_ms": total_call_ms,
        "mean_ms_per_output_frame": mean_ms,
        "timing_scope": (
            "Sum of synchronized infer_image calls after one-frame warm-up; "
            "includes official preprocessing, forward, output resizing and CPU transfer; "
            "excludes decoding, model loading, validation, progress logging, "
            "output-array assignment and file saving"
        ),
        "timing_repetitions": 1,
        "pytorch_peak_allocated_mib": peak_allocated_mib,
        "pytorch_peak_reserved_mib": peak_reserved_mib,
        "memory_scope": (
            "PyTorch CUDA peak statistics reset after warm-up; includes resident model; "
            "reserved memory includes cached blocks; not total device usage"
        ),
        "environment": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "os": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torchvision": package_version("torchvision"),
            "xformers": package_version("xformers"),
            "torch_cuda_build": torch.version.cuda,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "torch_cpu_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "gpu": gpu.name,
            "gpu_total_mib": gpu.total_memory / (1024 ** 2),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        },
    }

    # Write only to a new directory, after all selected frames pass the checks.
    save_predictions(out, depths, info)


    print("Prediction shape / dtype:", depths.shape, depths.dtype)
    print("Finite pixels:", info["finite_pixels"], "/", depths.size)
    print("Warm-up calls / measured calls:", 1, len(call_times_ms))
    print(f"Full-clip relative min / max: {vmin:.6f} / {vmax:.6f}")
    print(f"Total measured inference calls: {total_call_ms:.2f} ms")
    print(f"Mean per output frame: {mean_ms:.2f} ms")
    print(f"PyTorch peak allocated: {peak_allocated_mib:.2f} MiB")
    print(f"PyTorch peak reserved: {peak_reserved_mib:.2f} MiB")
    print("Formal DA-V2 prediction checks: PASS")
    print("Saved to:", out)


if __name__ == "__main__":
    main()
