"""Cache dense frozen UniDepthV2 features from NYU development RGB."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import time

import h5py
import numpy as np

from extract_nyu_encoder_features import load_frozen_model
from inspect_unidepth_sample import MANIFEST_PATH, read_json, sha256_file
from nyu_data import DATA_PATH, ROOT, SPLIT_PATH, load_nyu_splits
from run_nyu_camera_depth_independent import CAMERA_RUN, checked_file
from run_nyu_scale_tradeoff import BASE, read_rows, save_json


OUTPUT = BASE / "spatial_residual_independent_20261115"
BASELINE = BASE / "development_baseline"
GRID = (35, 46)
FEATURE_COUNT = 322


def extract(model, rgb, network_input):
    """Read camera-prompted features and pooled final decoder features in one RGB pass."""
    import torch
    from torch.nn import functional as F

    late = []
    observed = []

    def collect_encoder(_encoder, inputs):
        tensor = inputs[0]
        observed.append({
            "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "cuda_autocast_enabled": bool(torch.is_autocast_enabled()),
            "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
        })

    def collect_decoder(_layer, _inputs, output):
        assert output.shape == (1, 280, 368, 64), output.shape
        late.append(F.avg_pool2d(output.permute(0, 3, 1, 2).float(), kernel_size=8))

    encoder_hook = model.pixel_encoder.register_forward_pre_hook(collect_encoder)
    decoder_hook = model.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(collect_decoder)
    try:
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        with torch.inference_mode():
            result = model.infer(tensor)
            early = result["depth_features"].float()
            assert early.shape == (1, 256, *GRID), early.shape
            assert len(late) == 1 and observed == [network_input], observed
            depth = result["depth"].float()
            assert depth.shape == (1, 1, 480, 640)
            coarse_depth = F.adaptive_avg_pool2d(depth.clamp_min(1e-6).log(), GRID)
            coarse_confidence = F.adaptive_avg_pool2d(result["confidence"].float().clamp_min(1e-6).log(), GRID)
            features = torch.cat((early, late[0], coarse_depth, coarse_confidence), dim=1)
            features = features[0].permute(1, 2, 0).contiguous().half().cpu().numpy()
            intrinsics = result["intrinsics"][0].float().cpu().numpy()
            depth = depth[0, 0].cpu().numpy()
    finally:
        encoder_hook.remove()
        decoder_hook.remove()
    assert features.shape == (*GRID, FEATURE_COUNT) and np.isfinite(features).all()
    return features, intrinsics, depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "development_features")
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if not args.execute:
        print(f"Use --execute to create {output}")
        return
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows = read_rows("development")
    indices = np.array([int(row["python_index"]) for row in rows])
    baseline = read_json(BASELINE / "run_info.json")
    assert np.array_equal(indices, load_nyu_splits()["development"])
    assert np.array_equal(indices, baseline["python_indices"])
    assert baseline["network_input"]["shape"] == [1, 3, 490, 644]
    camera_path = checked_file(CAMERA_RUN, "camera_features.npz")
    with np.load(camera_path, allow_pickle=False) as camera:
        assert np.array_equal(camera["indices"], indices)
        expected_intrinsics = camera["intrinsics"]
    source_paths = [
        Path(__file__).resolve(), Path(__file__).with_name("extract_nyu_encoder_features.py").resolve(),
        BASELINE / "run_info.json", BASELINE / "per_image_metrics.csv", camera_path,
        ROOT / "scripts/nyu_runtime.py", SPLIT_PATH, MANIFEST_PATH,
    ]
    source_hashes = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in source_paths}
    save_json(output / "protocol.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": "795 official NYU development RGB images, frozen checkpoint, RGB-only default infer",
        "grid": GRID, "channels": FEATURE_COUNT,
        "feature_layout": ["256 camera-prompted decoder latents", "64 pooled final decoder projection",
                           "average log raw depth", "average log model confidence output"],
        "quantization": "Store aligned grid features as float16, train residual head in float32",
        "source_sha256": source_hashes,
    })
    model = load_frozen_model(baseline)
    import torch
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings

    padding, _ = get_paddings((480, 640), model.shape_constraints["ratio_bounds"])
    assert padding == (0, 0, 0, 0), padding
    path = output / "features.npy"
    cache = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(len(indices), *GRID, FEATURE_COUNT)
    )
    with h5py.File(DATA_PATH, "r") as data:
        for position, (index, row) in enumerate(zip(indices, rows)):
            rgb = np.ascontiguousarray(data["images"][index].transpose(2, 1, 0))
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == row["rgb_array_sha256"]
            features, intrinsics, depth = extract(model, rgb, baseline["network_input"])
            prediction_path = BASELINE / row["prediction_file"]
            payload = prediction_path.read_bytes()
            assert hashlib.sha256(payload).hexdigest() == row["prediction_sha256"]
            historical = np.load(io.BytesIO(payload), allow_pickle=False)
            assert np.array_equal(depth, historical), index
            assert np.array_equal(intrinsics, expected_intrinsics[position]), index
            cache[position] = features
            if (position + 1) % 100 == 0:
                print(f"Frozen dense features {position + 1}/795", flush=True)
    cache.flush()
    del cache
    np.save(output / "indices.npy", indices, allow_pickle=False)
    assert all(sha256_file(ROOT / name) == digest for name, digest in source_hashes.items())
    save_json(output / "summary.json", {
        "development_images": len(indices), "raw_depth_maps_reproduced": len(indices),
        "predicted_intrinsics_reproduced": len(indices), "test_rgb_gt_or_predictions_read": False,
        "gpu": torch.cuda.get_device_name(), "wall_seconds": time.perf_counter() - started,
        "network_input": baseline["network_input"], "source_commit": baseline["source_commit"],
        "checkpoint_revision": baseline["checkpoint_revision"], "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })
    save_json(output / "completion.json", {
        "status": "complete",
        "artifacts_sha256": {file.name: sha256_file(file) for file in output.iterdir()},
    })
    print("Dense development cache verified and complete.", flush=True)


if __name__ == "__main__":
    main()
