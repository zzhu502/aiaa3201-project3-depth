"""Run one NYU test comparison with a previously frozen spatial residual head."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import time

import h5py
import numpy as np

from extract_nyu_encoder_features import load_frozen_model
from extract_nyu_spatial_residual_independent import OUTPUT, extract
from inspect_unidepth_sample import read_json, sha256_file
from nyu_data import DATA_PATH, ROOT, SAMPLE_COUNT, load_nyu_splits, read_nyu_sample
from nyu_metrics import (
    DELTA1_THRESHOLD, EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth,
)
from run_nyu_calibration import read_strings
from run_nyu_spatial_residual_independent import (
    BASE, DEVICE, METRICS, OPTIONS, ResidualHead, compare, count_parameters, require_runtime, torch, upsample,
)
from run_nyu_scale_tradeoff import read_rows, save_csv, save_json


FINAL = OUTPUT / "final_frozen"
OUTPUT_TEST = OUTPUT / "test_once"
METHODS = ("raw", "global_B", "camera_scale", "spatial_residual")


def verify_artifacts(directory, manifest):
    for filename, expected in manifest.items():
        assert sha256_file(directory / filename) == expected, filename


def read_frozen(directory, development):
    completed = read_json(directory / "completion.json")
    assert completed["status"] == "frozen"
    verify_artifacts(directory, completed["artifacts_sha256"])
    protocol = read_json(directory / "development_protocol.json")
    assert protocol["development_only"] is True
    verify_artifacts(ROOT, protocol["source_sha256"])
    model = read_json(directory / "model.json")
    selection = read_json(directory / "selection.json")
    assert model["fit_indices"] == development.tolist() and model["fit_images"] == 795
    assert model["test_rgb_gt_predictions_or_metrics_read"] is False
    assert selection["test_rgb_gt_predictions_or_metrics_read"] is False
    assert (model["architecture"], model["strength"]) == (selection["architecture"], selection["strength"])
    assert (model["architecture"], model["strength"]) in OPTIONS and model["architecture"] != "pooled"
    assert np.isfinite(model["camera"]["parameters"]).all()
    assert np.isfinite(model["camera"]["mean_focal"]) and model["global_B"]["scale"] > 0
    assert sha256_file(directory / model["weights"]) == model["weights_sha256"]
    return model, protocol["source_sha256"]


def load_head(directory, config):
    with np.load(directory / config["weights"], allow_pickle=False) as archive:
        weights = {name: torch.from_numpy(archive[name]) for name in archive.files}
    assert all(torch.isfinite(values).all() for values in weights.values())
    head = ResidualHead(
        config["architecture"], weights["pooled_mean"], weights["pooled_std"], weights["local_std"],
    ).to(DEVICE).eval().requires_grad_(False)
    head.load_state_dict(weights, strict=True)
    assert count_parameters(head) == config["head_parameters"]
    return head


@torch.inference_mode()
def predict(model, head, config, rgb):
    """Produce raw and spatial depths and the frozen RGB-derived camera scale."""
    features, intrinsics, raw = extract(model, rgb, config["network_input"])
    assert np.isfinite(raw).all() and (raw > 0).all()
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    assert fx > 0 and fy > 0
    log_focal = .5 * (np.log(fx / IMAGE_SHAPE[1]) + np.log(fy / IMAGE_SHAPE[0]))
    intercept, slope = config["camera"]["parameters"]
    camera = float(np.exp(intercept + slope * (log_focal - config["camera"]["mean_focal"])))
    tiles = torch.from_numpy(features)[None].to(DEVICE)
    _, pooled = torch.var_mean(tiles.float(), dim=(1, 2), correction=0)
    field = upsample(head(tiles, pooled))[0].double().cpu().numpy()
    corrected = (raw.astype(np.float64) * camera) * np.exp(config["strength"] * field)
    assert np.isfinite(corrected).all() and (corrected > 0).all()
    return raw, corrected, camera, float(log_focal)


@torch.inference_mode()
def predict_raw(model, rgb):
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    return model.infer(tensor)["depth"][0, 0].float().cpu().numpy()


def timed(inference, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = inference(*args)
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def read_rgb(data, index):
    images = data["images"]
    assert images.shape == (SAMPLE_COUNT, 3, 640, 480) and images.dtype == np.uint8
    return np.ascontiguousarray(images[index].transpose(2, 1, 0))


def measure_development_efficiency(source, model, head, config, development):
    """Warm up and compare latency on the same 24 development images."""
    ids = development[::33][:24]
    assert len(ids) == 24
    images = [read_rgb(source, index) for index in ids]
    table = {}
    for name, function, args in (
        ("raw", predict_raw, (model,)), ("spatial_residual", predict, (model, head, config)),
    ):
        for rgb in images[:4]:
            function(*args, rgb)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = [timed(function, *args, rgb)[1] for rgb in images]
        table[name] = {
            "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.quantile(times, .95)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
    return {"images": ids.tolist(), "measurements": table,
            "scope": "One RGB-to-depth call, batch 1, with CUDA synchronization and implemented transfers. "
                     "Excludes HDF5 reading, output writing, and scoring."}


def lock_predictions(output, model, head, config, development, test, frozen_hash):
    """Save every test prediction before opening test labels or historical scores."""
    paths = {name: output / f"{name}_prediction.npy" for name in ("raw", "spatial_residual")}
    raw = np.lib.format.open_memmap(paths["raw"], mode="w+", dtype=np.float32, shape=(len(test), *IMAGE_SHAPE))
    spatial = np.lib.format.open_memmap(
        paths["spatial_residual"], mode="w+", dtype=np.float64, shape=(len(test), *IMAGE_SHAPE)
    )
    records = []
    with h5py.File(DATA_PATH, "r") as source:
        benchmark = measure_development_efficiency(source, model, head, config, development)
        torch.cuda.reset_peak_memory_stats()
        for position, index in enumerate(test):
            rgb = read_rgb(source, index)
            (raw_depth, corrected, scale, focal), elapsed = timed(predict, model, head, config, rgb)
            assert raw_depth.shape == corrected.shape == IMAGE_SHAPE
            raw[position], spatial[position] = raw_depth, corrected
            payload = io.BytesIO()
            np.save(payload, raw_depth, allow_pickle=False)
            records.append({
                "python_index": int(index), "camera_scale": scale, "log_normalized_focal": focal,
                "rgb_array_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "raw_npy_sha256": hashlib.sha256(payload.getbuffer()).hexdigest(),
                "spatial_infer_ms": elapsed,
            })
            if (position + 1) % 100 == 0:
                print(f"Frozen inference {position + 1}/654 test RGB images", flush=True)
    raw.flush()
    spatial.flush()
    del raw, spatial
    save_csv(output / "prediction_manifest.csv", records)
    inference_time = [row["spatial_infer_ms"] for row in records]
    save_json(output / "efficiency.json", {
        "device": torch.cuda.get_device_name(),
        "processing": "Frozen UniDepthV2 ViT-S RGB 490x644 internal input, official FP16 autocast. "
                      "FP16 feature grid, FP32 residual head and interpolation, FP64 depth correction.",
        "development_matched_benchmark": benchmark,
        "test_spatial_pipeline": {
            "images": len(records), "mean_ms": float(np.mean(inference_time)),
            "median_ms": float(np.median(inference_time)), "p95_ms": float(np.quantile(inference_time, .95)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        },
    })
    save_json(output / "predictions_frozen.json", {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rgb_images": len(records), "test_gt_or_historical_metrics_read": False,
        "frozen_model_sha256": frozen_hash,
        "frozen_global_B_scale": config["global_B"]["scale"],
        "comparison_encoding": "Raw and spatial full depth arrays. Global_B and camera depths are "
                               "float64 raw multiplied by the frozen global scale or per-image RGB-derived scale.",
        "artifacts_sha256": {
            file.name: sha256_file(file) for file in (*paths.values(), output / "prediction_manifest.csv")
        },
    })
    print("All 654 test predictions locked and hashed. Starting the one scoring pass.", flush=True)


def score_locked_predictions(output, test, config):
    sealed = read_json(output / "predictions_frozen.json")
    assert sealed["test_gt_or_historical_metrics_read"] is False and sealed["test_rgb_images"] == len(test)
    verify_artifacts(output, sealed["artifacts_sha256"])
    save_json(output / "scoring_started.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "predictions_frozen_sha256": sha256_file(output / "predictions_frozen.json"),
    })
    # Historical results serve only to verify the already locked comparisons.
    historical = {int(row["python_index"]): row for row in read_rows("test")}
    global_csv = BASE / "test_calibrated/per_image_metrics.csv"
    with global_csv.open(encoding="utf-8", newline="") as stream:
        old_b = {int(row["python_index"]): row for row in csv.DictReader(stream)}
    assert set(historical) == set(old_b) == set(test)
    with (output / "prediction_manifest.csv").open(encoding="utf-8", newline="") as stream:
        inference = list(csv.DictReader(stream))
    assert [int(row["python_index"]) for row in inference] == test.tolist()
    raw = np.load(output / "raw_prediction.npy", mmap_mode="r", allow_pickle=False)
    spatial = np.load(output / "spatial_residual_prediction.npy", mmap_mode="r", allow_pickle=False)
    assert raw.shape == spatial.shape == (654, *IMAGE_SHAPE)
    values = np.empty((len(METHODS), len(test), len(METRICS)))
    records, scenes = [], []
    scale_b = config["global_B"]["scale"]
    with h5py.File(DATA_PATH, "r") as source:
        names = read_strings(source, "scenes")
        for position, (index, row) in enumerate(zip(test, inference)):
            old = historical[index]
            assert row["rgb_array_sha256"] == old["rgb_array_sha256"]
            if row["raw_npy_sha256"] != old["prediction_sha256"]:
                # NumPy file headers may vary, while the underlying depth must stay identical.
                path = BASE / "test_baseline" / old["prediction_file"]
                assert sha256_file(path) == old["prediction_sha256"]
                assert np.array_equal(raw[position], np.load(path, allow_pickle=False))
            truth = np.ascontiguousarray(source["depths"][index].T)
            assert hashlib.sha256(truth.tobytes()).hexdigest() == old["gt_array_sha256"]
            assert float(old_b[index]["scale"]) == scale_b
            raw64 = raw[position].astype(np.float64)
            predictions = (raw[position], raw64 * scale_b, raw64 * float(row["camera_scale"]), spatial[position])
            scene = names[index]
            scenes.append(scene)
            for j, (method, prediction) in enumerate(zip(METHODS, predictions)):
                measured = evaluate_nyu_depth(prediction, truth)
                if method == "raw":
                    assert all(abs(measured[k] - float(old[k])) < 1e-12 for k in METRICS)
                if method == "global_B":
                    assert all(abs(measured[k] - float(old_b[index][f"calibrated_{k}"])) < 1e-12 for k in METRICS)
                values[j, position] = [measured[key] for key in METRICS]
                records.append({"python_index": int(index), "scene": scene, "method": method, **measured})
            if (position + 1) % 200 == 0:
                print(f"Official course metrics scored {position + 1}/654", flush=True)
    assert len(records) == len({(row["python_index"], row["method"]) for row in records}) == 2616
    save_csv(output / "per_image_metrics.csv", records)
    return values, scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--frozen-dir", type=Path, default=FINAL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_TEST)
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if not args.execute:
        print(f"Use --execute after freezing the final model to create {output}")
        return
    require_runtime()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    frozen = ROOT / args.frozen_dir
    splits = load_nyu_splits()
    config, source_hashes = read_frozen(frozen, splits["development"])
    frozen_hash = sha256_file(frozen / "model.json")
    assert datetime.fromisoformat(config["frozen_at_utc"]) < datetime.now(timezone.utc)
    output.mkdir(parents=True, exist_ok=False)
    baseline = read_json(BASE / "development_baseline/run_info.json")
    for key in ("checkpoint_revision", "source_commit", "network_input"):
        assert config[key] == baseline[key]
    model = load_frozen_model(baseline)
    head = load_head(frozen, config)
    save_json(output / "protocol.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "One final test evaluation. All methods use the same pinned RGB-only raw depth and official indices.",
        "architecture": config["architecture"], "strength": config["strength"],
        "frozen_model_sha256": frozen_hash, "frozen_bundle_sha256": sha256_file(frozen / "completion.json"),
        "methods": METHODS, "test_image_count": len(splits["test"]), "fit_or_alignment_in_evaluation": False,
        "image_size_hw": IMAGE_SHAPE, "crop_yx": [EVAL_CROP[0].start, EVAL_CROP[0].stop,
                                                 EVAL_CROP[1].start, EVAL_CROP[1].stop],
        "gt_range_m_exclusive": [MIN_DEPTH_M, MAX_DEPTH_M],
        "prediction_clip_range_m": [MIN_DEPTH_M, MAX_DEPTH_M], "delta1_strict_threshold": DELTA1_THRESHOLD,
        "aggregation": "Average the 654 per-image AbsRel, RMSE and delta1 values with equal weights.",
    })
    lock_predictions(output, model, head, config, splits["development"], splits["test"], frozen_hash)
    del model, head
    torch.cuda.empty_cache()
    values, scenes = score_locked_predictions(output, splits["test"], config)
    assert sha256_file(frozen / "model.json") == frozen_hash
    verify_artifacts(frozen, read_json(frozen / "completion.json")["artifacts_sha256"])
    verify_artifacts(ROOT, source_hashes)
    references = values[:-1]
    _, scene_ids = np.unique(scenes, return_inverse=True)
    comparisons = {name: compare(values[-1], baseline, scene_ids)
                   for name, baseline in zip(METHODS[:-1], references)}
    summary = {
        "images": len(splits["test"]), "scenes": len(set(scenes)),
        "architecture": config["architecture"], "strength": config["strength"],
        "model_sha256": frozen_hash,
        "methods": {method: dict(zip(METRICS, row.tolist())) for method, row in zip(METHODS, values.mean(axis=1))},
        "spatial_vs_references": comparisons,
        "spatial_joint_target_vs_B": comparisons["global_B"]["all_three_improve"]
                                     and comparisons["global_B"]["absrel_relative_reduction"] >= .1,
        "test_predictions_locked_before_gt": True, "test_fit_or_alignment": False,
        "historical_raw_and_global_B_metrics_reproduced": True,
        "wall_seconds": time.perf_counter() - started,
    }
    save_json(output / "summary.json", summary)
    save_json(output / "completion.json", {
        "status": "complete",
        "artifacts_sha256": {path.name: sha256_file(path) for path in output.iterdir()},
    })
    for method, metrics in summary["methods"].items():
        print(method, metrics, flush=True)


if __name__ == "__main__":
    main()
