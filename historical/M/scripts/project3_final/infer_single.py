"""Single-image pure-PyTorch inference and depth-aware background blur CLI.

Takes any 480x640 RGB PNG, loads the local frozen UniDepthV2 ViT-S backbone,
frozen camera-scale configuration (`model.json`), and frozen spatial residual
head (`spatial_weights.npz`) in pure PyTorch (no TensorRT), and writes:
  - `raw_depth.npy`      (float32, 480x640, meters)
  - `spatial_depth.npy`  (float32, 480x640, meters)
  - `raw_blur.png`       (480x640 uint8 RGB, 2.0-2.5 m smoothstep, sigma=8 px)
  - `spatial_blur.png`   (480x640 uint8 RGB, identical blur parameters)
  - `inference_info.json` (provenance, timing, and output checksums)
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CANDIDATE, sha256_file
import evaluate_nyu_spatial_residual_independent as evaluator
from inspect_unidepth_sample import MANIFEST_PATH
from nyu_metrics import IMAGE_SHAPE
from render_nyu_background_blur import (
    BLUR_SIGMA_PX,
    BLUR_TRUNCATE,
    SHARP_LIMIT_M,
    TRANSITION_M,
    blur_weight,
    composite,
    make_blurred_rgb,
)
from reproduce import NETWORK_INPUT, model_settings
from run_nyu_spatial_residual_independent import DEVICE, ResidualHead, count_parameters, require_runtime, torch


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path)


def load_rgb_png(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb_img = img.convert("RGB")
        rgb = np.array(rgb_img, dtype=np.uint8, copy=True, order="C")
    if rgb.shape != (*IMAGE_SHAPE, 3):
        raise ValueError(
            f"Expected a 480x640 RGB image (H=480, W=640, C=3); got shape {rgb.shape} from {path}"
        )
    return rgb


def load_frozen_head(model_json_path: Path, weights_path: Path):
    config = read_json(model_json_path)
    expected_sha = config.get("weights_sha256")
    actual_sha = sha256_file(weights_path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Weights SHA-256 mismatch for {weights_path}: expected {expected_sha}, got {actual_sha}"
        )
    if config.get("architecture") != "mlp_field":
        raise ValueError(f"Unsupported architecture in {model_json_path}: {config.get('architecture')}")
    if not np.isfinite(config["camera"]["parameters"]).all():
        raise ValueError("Non-finite camera parameters in model.json.")
    if not np.isfinite(config["camera"]["mean_focal"]):
        raise ValueError("Non-finite mean_focal in model.json.")

    with np.load(weights_path, allow_pickle=False) as archive:
        state = {name: torch.from_numpy(archive[name]) for name in archive.files}
    if not all(torch.isfinite(tensor).all() for tensor in state.values()):
        raise ValueError("Non-finite values in spatial_weights.npz.")

    head = ResidualHead(
        config["architecture"],
        state["pooled_mean"],
        state["pooled_std"],
        state["local_std"],
    ).to(DEVICE).eval().requires_grad_(False)
    head.load_state_dict(state, strict=True)
    if "head_parameters" in config and count_parameters(head) != int(config["head_parameters"]):
        raise ValueError(
            f"Head parameter count mismatch: expected {config['head_parameters']}, got {count_parameters(head)}"
        )
    return config, head, actual_sha


def build_backbone_settings(config: dict) -> dict:
    settings = model_settings()
    for key in ("checkpoint_revision", "source_commit"):
        if key in config and config[key] != settings[key]:
            raise ValueError(f"model.json {key}={config[key]} does not match {MANIFEST_PATH} ({settings[key]}).")
    if "network_input" in config and config["network_input"] != NETWORK_INPUT:
        raise ValueError(f"Unexpected network_input in model.json: {config['network_input']}")
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input 480x640 RGB PNG path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for depth NPYs and blur PNGs.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=CANDIDATE,
        help="Directory containing frozen model.json and spatial_weights.npz.",
    )
    parser.add_argument("--model-json", type=Path, default=None, help="Optional explicit path to model.json.")
    parser.add_argument("--weights", type=Path, default=None, help="Optional explicit path to spatial_weights.npz.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory.")
    args = parser.parse_args()

    require_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("Pure-PyTorch UniDepthV2 inference requires a CUDA-capable GPU.")

    input_path = resolve_path(args.input)
    out_dir = resolve_path(args.output_dir)
    model_dir = resolve_path(args.model_dir)
    model_json_path = resolve_path(args.model_json) if args.model_json else (model_dir / "model.json")
    weights_path = resolve_path(args.weights) if args.weights else (model_dir / "spatial_weights.npz")

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")
    if not model_json_path.is_file():
        raise FileNotFoundError(f"Frozen model.json not found: {model_json_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Frozen spatial_weights.npz not found: {weights_path}")
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir} (pass --overwrite)")

    rgb = load_rgb_png(input_path)
    config, head, weights_sha = load_frozen_head(model_json_path, weights_path)
    model_json_sha = sha256_file(model_json_path)
    backbone_settings = build_backbone_settings(config)

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(False)
    model = evaluator.load_frozen_model(backbone_settings)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    raw64_or_32, spatial64, camera_scale, log_focal = evaluator.predict(model, head, config, rgb)
    torch.cuda.synchronize()
    infer_ms = 1000.0 * (time.perf_counter() - t0)
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (2**20)

    raw_f32 = np.asarray(raw64_or_32, dtype=np.float32)
    spatial_f32 = np.asarray(spatial64, dtype=np.float32)
    assert raw_f32.shape == spatial_f32.shape == IMAGE_SHAPE
    assert np.isfinite(raw_f32).all() and (raw_f32 > 0).all()
    assert np.isfinite(spatial_f32).all() and (spatial_f32 > 0).all()
    max_f32_cast_diff_m = float(np.max(np.abs(spatial_f32.astype(np.float64) - spatial64)))

    # Render matched background blur using the exact project application helper.
    t_blur0 = time.perf_counter()
    blurred = make_blurred_rgb(rgb)
    raw_blur = composite(rgb, blurred, blur_weight(raw_f32))
    spatial_blur = composite(rgb, blurred, blur_weight(spatial_f32))
    blur_ms = 1000.0 * (time.perf_counter() - t_blur0)

    changed_frac = float(np.mean(np.any(raw_blur != spatial_blur, axis=2)))

    out_dir.mkdir(parents=True, exist_ok=args.overwrite)
    raw_npy_path = out_dir / "raw_depth.npy"
    spatial_npy_path = out_dir / "spatial_depth.npy"
    raw_blur_path = out_dir / "raw_blur.png"
    spatial_blur_path = out_dir / "spatial_blur.png"
    info_path = out_dir / "inference_info.json"

    np.save(raw_npy_path, raw_f32, allow_pickle=False)
    np.save(spatial_npy_path, spatial_f32, allow_pickle=False)
    Image.fromarray(raw_blur).save(raw_blur_path)
    Image.fromarray(spatial_blur).save(spatial_blur_path)

    # Read back saved outputs to confirm lossless persistence.
    assert np.array_equal(np.load(raw_npy_path, allow_pickle=False), raw_f32)
    assert np.array_equal(np.load(spatial_npy_path, allow_pickle=False), spatial_f32)
    with Image.open(raw_blur_path) as check_raw:
        assert np.array_equal(np.asarray(check_raw), raw_blur)
    with Image.open(spatial_blur_path) as check_sp:
        assert np.array_equal(np.asarray(check_sp), spatial_blur)

    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": "pure_pytorch",
        "tensorrt_used": False,
        "device": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "input_png": str(input_path),
        "input_png_sha256": sha256_file(input_path),
        "input_rgb_array_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "model_json": str(model_json_path),
        "model_json_sha256": model_json_sha,
        "weights_npz": str(weights_path),
        "weights_npz_sha256": weights_sha,
        "architecture": config["architecture"],
        "strength_alpha": float(config["strength"]),
        "camera_scale": float(camera_scale),
        "log_normalized_focal": float(log_focal),
        "depth_stats_m": {
            "raw": {
                "dtype": "float32",
                "min": float(raw_f32.min()),
                "median": float(np.median(raw_f32)),
                "max": float(raw_f32.max()),
            },
            "spatial": {
                "dtype": "float32",
                "min": float(spatial_f32.min()),
                "median": float(np.median(spatial_f32)),
                "max": float(spatial_f32.max()),
                "max_abs_diff_vs_fp64_m": max_f32_cast_diff_m,
            },
        },
        "blur_parameters": {
            "sharp_limit_m": SHARP_LIMIT_M,
            "transition_width_m": TRANSITION_M,
            "gaussian_sigma_px": BLUR_SIGMA_PX,
            "gaussian_truncate": BLUR_TRUNCATE,
            "boundary_mode": "reflect",
            "changed_pixel_fraction_raw_vs_spatial": changed_frac,
        },
        "timing": {
            "pytorch_infer_ms": infer_ms,
            "cpu_blur_render_ms": blur_ms,
            "peak_gpu_allocated_mib": peak_alloc_mib,
        },
        "outputs_sha256": {
            p.name: sha256_file(p)
            for p in (raw_npy_path, spatial_npy_path, raw_blur_path, spatial_blur_path)
        },
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Single-image inference complete -> {out_dir}")
    print(f"  Device: {info['device']} | PyTorch infer: {infer_ms:.2f} ms | Peak GPU: {peak_alloc_mib:.2f} MiB")
    print(f"  Camera scale: {camera_scale:.6f} | Strength alpha: {config['strength']}")
    print(
        f"  Raw depth [min/med/max]: {raw_f32.min():.3f} / {np.median(raw_f32):.3f} / {raw_f32.max():.3f} m"
    )
    print(
        f"  Spatial depth [min/med/max]: {spatial_f32.min():.3f} / {np.median(spatial_f32):.3f} / {spatial_f32.max():.3f} m "
        f"(fp32 vs fp64 max diff: {max_f32_cast_diff_m:.3e} m)"
    )
    print(f"  Blur changed pixels (raw vs spatial): {100.0 * changed_frac:.2f}%")


if __name__ == "__main__":
    main()
