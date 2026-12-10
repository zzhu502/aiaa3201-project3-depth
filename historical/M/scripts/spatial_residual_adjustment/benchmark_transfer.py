"""Check and time a GPU-resident spatial-feature path on development RGB only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np

import evaluate_nyu_spatial_residual_independent as frozen
from extract_nyu_spatial_residual_independent import BASELINE, FEATURE_COUNT, GRID, extract
from nyu_data import load_nyu_splits
from run_development import ADJUSTMENT, FEATURES, spatial, torch
from run_nyu_scale_tradeoff import save_json


@torch.inference_mode()
def extract_device(model, rgb, encoder_spec):
    # Match the official extractor operations and FP16 conversion order.
    from torch.nn import functional as F

    observed, late = [], []

    def record_encoder(_encoder, inputs):
        tensor = inputs[0]
        observed.append({"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                         "cuda_autocast_enabled": bool(torch.is_autocast_enabled()),
                         "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda"))})

    def record_decoder(_module, _inputs, output):
        assert output.shape == (1, 280, 368, 64)
        late.append(F.avg_pool2d(output.permute(0, 3, 1, 2).float(), kernel_size=8))

    encoder = model.pixel_encoder.register_forward_pre_hook(record_encoder)
    decoder = model.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(record_decoder)
    try:
        result = model.infer(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
        early, depth = result["depth_features"].float(), result["depth"].float()
        assert early.shape == (1, 256, *GRID) and observed == [encoder_spec] and len(late) == 1
        coarse_depth = F.adaptive_avg_pool2d(depth.clamp_min(1e-6).log(), GRID)
        coarse_confidence = F.adaptive_avg_pool2d(result["confidence"].float().clamp_min(1e-6).log(), GRID)
        channels = torch.cat((early, late[0], coarse_depth, coarse_confidence), dim=1)
        tiles = channels[0].permute(1, 2, 0).contiguous().half()
        assert tiles.shape == (*GRID, FEATURE_COUNT) and torch.isfinite(tiles).all()
        return tiles, result["intrinsics"][0].float().cpu().numpy(), depth[0, 0].cpu().numpy()
    finally:
        encoder.remove()
        decoder.remove()


@torch.inference_mode()
def predict_device(model, head, config, rgb):
    tiles, intrinsics, raw = extract_device(model, rgb, config["network_input"])
    assert np.isfinite(raw).all() and (raw > 0).all()
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    assert fx > 0 and fy > 0
    log_focal = .5 * (np.log(fx / 640) + np.log(fy / 480))
    intercept, slope = config["camera"]["parameters"]
    camera = float(np.exp(intercept + slope * (log_focal - config["camera"]["mean_focal"])))
    tiles = tiles[None]
    _, pooled = torch.var_mean(tiles.float(), dim=(1, 2), correction=0)
    field = spatial.upsample(head(tiles, pooled))[0].double().cpu().numpy()
    corrected = (raw.astype(np.float64) * camera) * np.exp(config["strength"] * field)
    assert np.isfinite(corrected).all() and (corrected > 0).all()
    return raw, corrected, camera, float(log_focal)


def main():
    output = ADJUSTMENT / "transfer_benchmark"
    output.mkdir(exist_ok=False)
    development = load_nyu_splits()["development"]
    config, _ = frozen.read_frozen(frozen.FINAL, development)
    indices = development[::33][:24]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(False)
    baseline = spatial.read_json(BASELINE / "run_info.json")
    model = frozen.load_frozen_model(baseline)
    head = frozen.load_head(frozen.FINAL, config)
    with h5py.File(frozen.DATA_PATH, "r") as source:
        images = [frozen.read_rgb(source, index) for index in indices]
    cached = np.load(spatial.checked_file(FEATURES, "features.npy"), mmap_mode="r", allow_pickle=False)
    position = {index: row for row, index in enumerate(development)}
    for index, rgb in zip(indices, images):
        original = extract(model, rgb, config["network_input"])
        resident = extract_device(model, rgb, config["network_input"])
        assert np.array_equal(original[0], resident[0].cpu().numpy())
        assert np.array_equal(original[0], cached[position[index]])
        assert np.array_equal(original[1], resident[1]) and np.array_equal(original[2], resident[2])
        original_outputs = frozen.predict(model, head, config, rgb)
        resident_outputs = predict_device(model, head, config, rgb)
        assert all(np.array_equal(a, b) for a, b in zip(original_outputs, resident_outputs))
        # Use the saved RGB-only development inference as an additional independent reference.
        saved_raw = np.load(BASELINE / "predictions" / f"{index:06d}.npy", allow_pickle=False)
        assert np.array_equal(resident_outputs[0], saved_raw)

    paths = {"host_round_trip": frozen.predict, "gpu_resident_features": predict_device}
    records = {name: [] for name in paths}
    peak = {name: [] for name in paths}
    for round_ in range(6):
        for pos, rgb in enumerate(images):
            order = list(paths)[::1 if (pos + round_) % 2 == 0 else -1]
            for name in order:
                torch.cuda.reset_peak_memory_stats()
                _measured, elapsed = frozen.timed(paths[name], model, head, config, rgb)
                records[name].append(elapsed)
                peak[name].append(torch.cuda.max_memory_allocated() / 2**20)
    means = {name: float(np.mean(times)) for name, times in records.items()}
    save_json(output / "report.json", {
        "device": torch.cuda.get_device_name(), "dev_indices": indices.tolist(), "six_matched_rounds": True,
        "scope": "Warm batch-one RGB-to-depth, synchronized with no file IO or scoring. Alternating path order. Same frozen strength-1 head.",
        "feature_intrinsics_raw_and_corrected_bitwise_equal": True, "only_development_rgb_used": True,
        "timing_by_path": {name: {"mean_ms": means[name], "median_ms": float(np.median(times)),
                                  "p95_ms": float(np.quantile(times, .95)),
                                  "peak_allocated_mib": max(peak[name]), "times_ms": times}
                           for name, times in records.items()},
        "difference_in_mean_ms": means["gpu_resident_features"] - means["host_round_trip"],
        "official_inference_kept": True,
        "three_level_review": {"facts": "Compared exact feature/intrinsics/raw/corrected outputs on 24 verified development RGBs.",
                               "logic": "Same model/head/settings plus matched timing and alternating path order.",
                               "uncertainty": "Applies to the observed development sample and this hardware."},
    })
    print("Verified byte-identical outputs and timed the two paths on all 24 development images.", flush=True)


if __name__ == "__main__":
    main()
