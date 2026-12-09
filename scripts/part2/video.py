"""Run VDA Small offline on exactly the frames used by the DA-V2 baseline."""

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

from scripts.shared import video as shared


ROOT = shared.ROOT
REPO = ROOT / "third_party" / "Video-Depth-Anything"
CHECKPOINT = REPO / "checkpoints" / "video_depth_anything_vits.pth"
CHECKPOINT_SHA256 = (
    "13379300b739e659f076a59d52e9801bd"
    "8d38c541a7e71f73bbca4dcfb013609"
)
WARMUP_FRAMES = 32


def main():
    parser = argparse.ArgumentParser(
        description="VDA Small: official offline relative-depth inference."
    )
    parser.add_argument(
        "--clip", choices=tuple(shared.CLIPS), default="davis_rollercoaster"
    )
    args = parser.parse_args()
    expected = shared.CLIPS[args.clip]
    video = shared.VIDEO_DIR / f"{args.clip}.mp4"
    da_dir = ROOT / "outputs" / "video" / args.clip / "da_v2" / "baseline"
    out = ROOT / "outputs" / "video" / args.clip / "vda" / "baseline"

    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; stop before inference.")

    video_hash = shared.sha256_file(video)
    checkpoint_hash = shared.sha256_file(CHECKPOINT)
    if video_hash != expected["sha256"]:
        raise ValueError("Video SHA256 differs from the verified source.")
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 differs from the verified source.")

    frames_bgr, source_info = shared.read_clip(video, expected)
    frames_rgb = np.stack([
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr
    ])
    del frames_bgr
    frame_count, height, width, _ = frames_rgb.shape
    if frame_count < WARMUP_FRAMES:
        raise ValueError("This entry requires at least 32 selected frames.")
    rgb_hashes = [
        hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames_rgb
    ]

    # Verify identical inputs before loading the VDA model.
    da_info_path = da_dir / "run_info.json"
    da_info = json.loads(da_info_path.read_text(encoding="utf-8-sig"))
    da_prediction_hash = shared.sha256_file(da_dir / "relative_depth.npz")
    if da_prediction_hash != da_info["output_sha256"]["relative_depth.npz"]:
        raise ValueError("The saved DA-V2 prediction file has changed.")
    comparisons = {
        "video_sha256": video_hash,
        "selected_frames": frame_count,
        "source_fps": source_info["source_fps"],
        "frame_indices_python": list(range(frame_count)),
        "working_shape_thwc": list(frames_rgb.shape),
        "working_rgb_sha256": rgb_hashes,
        "max_res": shared.MAX_RES,
        "input_size": shared.INPUT_SIZE,
    }
    for name, value in comparisons.items():
        if da_info[name] != value:
            raise ValueError(f"Input/configuration mismatch with DA-V2: {name}")

    source_records = json.loads(
        (ROOT / "environment/upstream-sources.json").read_text(
            encoding="utf-8-sig"
        )
    )
    upstream = next(
        item for item in source_records
        if item["name"] == "Video-Depth-Anything"
    )
    model_files = sorted((REPO / "video_depth_anything").rglob("*.py"))
    model_files += sorted((REPO / "utils").rglob("*.py"))
    provenance = {
        "script_sha256": shared.sha256_file(Path(__file__)),
        "shared_input_code_path": Path(shared.__file__).resolve().relative_to(ROOT).as_posix(),
        "shared_input_code_sha256": shared.sha256_file(Path(shared.__file__)),
        "protocol_path": shared.PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": shared.sha256_file(shared.PROTOCOL),
        "upstream_source_record": upstream,
        "model_code_sha256": {
            path.relative_to(REPO).as_posix(): shared.sha256_file(path)
            for path in model_files
        },
        "da_reference_info_sha256": shared.sha256_file(da_info_path),
        "da_reference_prediction_sha256": da_prediction_hash,
    }

    sys.path.insert(0, str(REPO))
    from video_depth_anything.video_depth import (
        INFER_LEN, OVERLAP, VideoDepthAnything,
    )

    class ObservedVDA(VideoDepthAnything):
        """Record input shapes and precision without changing the forward method."""

        def forward(self, x):
            self.observed_calls.append({
                "shape_btchw": list(x.shape),
                "input_dtype": str(x.dtype),
                "autocast_enabled": torch.is_autocast_enabled(),
                "autocast_gpu_dtype": str(torch.get_autocast_gpu_dtype()),
            })
            return super().forward(x)

    model = ObservedVDA(
        encoder="vits", features=64,
        out_channels=[48, 96, 192, 384], metric=False,
    )
    model.observed_calls = []
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.eval().requires_grad_(False).to("cuda")

    fps = source_info["source_fps"]
    frame_step = INFER_LEN - OVERLAP
    expected_windows = len(range(0, frame_count, frame_step))
    print("Source video and checkpoint hashes: PASS")
    print("All selected RGB frames match DA-V2 baseline: PASS")
    print("Clip:", args.clip)
    print("Selected frames / source FPS:", frame_count, fps)
    print("Working frames (T, H, W, C):", list(frames_rgb.shape))
    print("Precision: official CUDA autocast FP16")
    print("Expected measured window calls:", expected_windows)

    with torch.inference_mode():
        print("Warm-up: first 32 frames; outputs will be discarded.", flush=True)
        warmup, warmup_fps = model.infer_video_depth(
            frames_rgb[:WARMUP_FRAMES], target_fps=fps,
            input_size=shared.INPUT_SIZE, device="cuda", fp32=False,
        )
        if warmup.shape != (WARMUP_FRAMES, height, width):
            raise ValueError("Unexpected warm-up output shape.")
        if not np.isfinite(warmup).all() or not np.isclose(warmup_fps, fps):
            raise ValueError("Warm-up output failed numerical/FPS checks.")
        del warmup
        warmup_calls = list(model.observed_calls)
        model.observed_calls.clear()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print("Running the full selected clip from frame 0...", flush=True)
        started = time.perf_counter()
        depths, returned_fps = model.infer_video_depth(
            frames_rgb, target_fps=fps,
            input_size=shared.INPUT_SIZE, device="cuda", fp32=False,
        )
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000

    peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
    depths = np.asarray(depths, dtype=np.float32)
    if depths.shape != (frame_count, height, width):
        raise ValueError("Prediction count or spatial dimensions do not match.")
    if not np.isfinite(depths).all() or not np.isclose(returned_fps, fps):
        raise ValueError("Formal output failed numerical/FPS checks.")
    if len(model.observed_calls) != expected_windows:
        raise ValueError("Unexpected number of measured window calls.")
    if not all(
        item["autocast_enabled"]
        and item["autocast_gpu_dtype"] == "torch.float16"
        for item in model.observed_calls
    ):
        raise ValueError("Expected official FP16 autocast was not active.")

    frame_stats = []
    for index, depth in enumerate(depths):
        low, high = float(depth.min()), float(depth.max())
        if high <= low:
            raise ValueError(f"Constant prediction at frame {index}.")
        frame_stats.append({
            "frame_index_python": index,
            "min": low, "median": float(np.median(depth)), "max": high,
            "zero_pct": float(np.count_nonzero(depth == 0) / depth.size * 100),
        })
    vmin, vmax = float(depths.min()), float(depths.max())
    gpu = torch.cuda.get_device_properties(0)

    info = {
        "purpose": "formal_offline_relative_video_depth",
        "paths_relative_to": "project root",
        "clip": args.clip,
        "video": video.relative_to(ROOT).as_posix(),
        "video_sha256": video_hash,
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        **provenance,
        **source_info,
        "returned_fps": float(returned_fps),
        "max_frames": shared.MAX_FRAMES,
        "frame_indices_python": list(range(frame_count)),
        "working_shape_thwc": list(frames_rgb.shape),
        "working_rgb_sha256": rgb_hashes,
        "all_inputs_match_da_baseline": True,
        "model": "Video Depth Anything Small",
        "encoder": "vits",
        "mode": "relative; offline; official window alignment retained",
        "precision": "Official CUDA autocast FP16; parameters remain FP32",
        "max_res": shared.MAX_RES,
        "input_size": shared.INPUT_SIZE,
        "external_resize": "OpenCV INTER_AREA; aspect ratio preserved",
        "inference_window_length": INFER_LEN,
        "inference_window_step": frame_step,
        "observed_forward_calls": model.observed_calls,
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
        "warmup": {
            "interface_calls": 1, "selected_frames": WARMUP_FRAMES,
            "prediction_discarded": True, "forward_calls": warmup_calls,
        },
        "measured_interface_calls": 1,
        "measured_window_calls": len(model.observed_calls),
        "total_inference_call_ms": elapsed_ms,
        "mean_ms_per_output_frame": elapsed_ms / frame_count,
        "timing_repetitions": 1,
        "timing_scope": (
            "One synchronized infer_video_depth call after 32-frame warm-up; "
            "includes official preprocessing, forward, output resizing, CPU transfer, "
            "window alignment, official progress display and shape recording; "
            "excludes decoding, model loading, output validation and file saving"
        ),
        "pytorch_peak_allocated_mib": peak_allocated_mib,
        "pytorch_peak_reserved_mib": peak_reserved_mib,
        "memory_scope": (
            "PyTorch CUDA peak statistics reset after warm-up; includes resident model; "
            "reserved memory includes cached blocks; not total device usage"
        ),
        "environment": {
            "python": sys.version.split()[0], "executable": sys.executable,
            "os": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__,
            "torchvision": shared.package_version("torchvision"),
            "xformers": shared.package_version("xformers"),
            "torch_cuda_build": torch.version.cuda,
            "opencv": cv2.__version__, "numpy": np.__version__,
            "torch_cpu_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "gpu": gpu.name, "gpu_total_mib": gpu.total_memory / (1024 ** 2),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        },
    }

    shared.save_predictions(out, depths, info)


    print("Prediction shape / dtype:", depths.shape, depths.dtype)
    print("Finite pixels:", info["finite_pixels"], "/", depths.size)
    print("Warm-up / measured windows:", len(warmup_calls), expected_windows)
    print("Measured network inputs:", [
        item["shape_btchw"] for item in model.observed_calls
    ])
    print(f"Full-clip relative min / max: {vmin:.6f} / {vmax:.6f}")
    print(f"Total measured inference call: {elapsed_ms:.2f} ms")
    print(f"Mean per output frame: {elapsed_ms / frame_count:.2f} ms")
    print(f"PyTorch peak allocated: {peak_allocated_mib:.2f} MiB")
    print(f"PyTorch peak reserved: {peak_reserved_mib:.2f} MiB")
    print("Formal VDA prediction checks: PASS")
    print("Saved to:", out)


if __name__ == "__main__":
    main()
