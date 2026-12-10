"""Evaluate the already frozen alpha-0.75 candidate in two ordered phases."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path

import h5py
import numpy as np

from common import (
    ADJUSTMENT, CANDIDATE, COURSE, COURSE_SHA256, HISTORICAL, METRICS, METHODS, NYU, ROOT, SPATIAL, TEST,
    hashes, read_csv, read_json, sha256_file, utc_now, verify_files, write_json,
)
import evaluate_nyu_spatial_residual_independent as evaluator
from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits
from nyu_metrics import DELTA1_THRESHOLD, EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M


def read_candidate(development):
    original, _ = evaluator.read_frozen(evaluator.FINAL, development)
    assert original["strength"] == 1.0
    seal = read_json(CANDIDATE / "completion.json")
    assert seal["status"] == "frozen_development_candidate"
    verify_files(CANDIDATE, seal["artifacts_sha256"])
    config = read_json(CANDIDATE / "model.json")
    assert config["scope"] == "development_only" and config["strength"] == 0.75
    assert config["fit_indices"] == development.tolist() and len(development) == 795
    assert config["test_rgb_gt_predictions_or_metrics_read"] is False
    assert config["candidate_test_evaluated"] is False and config["original_fit_reused"]
    assert all(config[key] == value for key, value in original.items() if key != "strength")
    original_model = evaluator.FINAL / "model.json"
    assert config["source_fitted_model_sha256"] == sha256_file(original_model)
    assert config["architecture"] == "mlp_field" and config["head_parameters"] == 5507
    assert config["weights_sha256"] == seal["artifacts_sha256"][config["weights"]]
    summary = ADJUSTMENT / "development/summary.json"
    confirmation = ADJUSTMENT / "confirmation/summary.json"
    readback = ADJUSTMENT / "confirmation/candidate_inference_readback.json"
    assert config["adjustment_summary_sha256"] == sha256_file(summary)
    assert config["second_seed_summary_sha256"] == sha256_file(confirmation)
    assert read_json(summary)["development_selection"] == "camera_mlp_075" and read_json(confirmation)["passed"]
    assert read_json(readback)["model_sha256"] == seal["artifacts_sha256"]["model.json"]
    assert read_json(readback)["status"] == "passed"
    scale = NYU / "calibration_final/frozen_scale.json"
    assert read_json(scale)["scale"] == config["global_B"]["scale"] == 0.9428609556447466
    assert sha256_file(COURSE) == COURSE_SHA256
    assert datetime.fromisoformat(config["candidate_sealed_utc"]) < datetime.fromisoformat(utc_now())
    records = hashes([
        COURSE, SPLIT_PATH, original_model, CANDIDATE / "completion.json", CANDIDATE / "model.json",
        CANDIDATE / config["weights"], summary, confirmation, readback, scale, Path(__file__),
        Path(evaluator.__file__), ROOT / "scripts/nyu_metrics.py", ROOT / "scripts/nyu_data.py",
    ])
    return config, records, read_json(readback)["samples"]


def preflight(model, head, config, samples):
    with h5py.File(DATA_PATH, "r") as source:
        for sample in samples:
            index = sample["python_index"]
            rgb = evaluator.read_rgb(source, index)
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == sample["rgb_sha256"]
            raw, depth, _, _ = evaluator.predict(model, head, config, rgb)
            expected = NYU / "development_baseline/predictions" / f"{index:06d}.npy"
            assert np.array_equal(raw, np.load(expected, allow_pickle=False))
            assert hashlib.sha256(depth.tobytes()).hexdigest() == sample["rgb_only_candidate_meters_sha256"]


def verify_controls(test):
    """Compare sealed prediction data and camera multipliers, before opening labels."""
    new_seal = read_json(TEST / "predictions_frozen.json")
    old_seal = read_json(HISTORICAL / "predictions_frozen.json")
    verify_files(TEST, new_seal["artifacts_sha256"])
    old_checks = {key: old_seal["artifacts_sha256"][key]
                  for key in ("prediction_manifest.csv", "raw_prediction.npy")}
    verify_files(HISTORICAL, old_checks)
    fields = ("python_index", "camera_scale", "log_normalized_focal", "rgb_array_sha256", "raw_npy_sha256")
    new_rows = read_csv(TEST / "prediction_manifest.csv")
    old_rows = read_csv(HISTORICAL / "prediction_manifest.csv")
    assert [int(row["python_index"]) for row in new_rows] == test.tolist()
    assert len(new_rows) == len(old_rows) == len(test) == 654
    assert all(all(new[key] == old[key] for key in fields) for new, old in zip(new_rows, old_rows))
    assert new_seal["artifacts_sha256"]["raw_prediction.npy"] == old_checks["raw_prediction.npy"]
    assert new_seal["frozen_global_B_scale"] == old_seal["frozen_global_B_scale"]
    assert new_seal["artifacts_sha256"]["spatial_residual_prediction.npy"] != old_seal["artifacts_sha256"]["spatial_residual_prediction.npy"]
    return old_checks


def infer(splits, config, sources, samples):
    evaluator.require_runtime()
    evaluator.torch.set_num_threads(2)
    evaluator.torch.use_deterministic_algorithms(False)
    baseline = read_json(NYU / "development_baseline/run_info.json")
    assert all(config[key] == baseline[key] for key in ("checkpoint_revision", "source_commit", "network_input"))
    model = evaluator.load_frozen_model(baseline)
    head = evaluator.load_head(CANDIDATE, config)
    preflight(model, head, config, samples)
    TEST.mkdir(parents=True, exist_ok=False)
    write_json(TEST / "protocol.json", {
        "started_utc": utc_now(),
        "scope": "One supplementary evaluation of the frozen alpha-0.75 candidate on the previously used official NYU split.",
        "historical_use": "Alpha 1.0 was evaluated and diagnosed on this split before alpha 0.75 was chosen using development folds.",
        "candidate_sealed_utc": config["candidate_sealed_utc"],
        "architecture": config["architecture"], "strength": config["strength"], "methods": METHODS,
        "frozen_model_sha256": sha256_file(CANDIDATE / "model.json"), "camera": config["camera"],
        "global_B_scale": config["global_B"]["scale"], "weight_sha256": config["weights_sha256"],
        "prediction_hw": IMAGE_SHAPE, "crop_yx": [[sl.start, sl.stop] for sl in EVAL_CROP],
        "gt_range_exclusive_m": [MIN_DEPTH_M, MAX_DEPTH_M], "clip_range_m": [MIN_DEPTH_M, MAX_DEPTH_M],
        "delta1_strict_threshold": DELTA1_THRESHOLD, "aggregation": "654 equal-weight per-image results",
        "input": "RGB-only; filled depths are accessed at scoring after verification", "fit_or_alignment": False,
        "preflight": {"dev_images_bitwise_reproduced": [row["python_index"] for row in samples],
                      "strict_cuda_determinism": False, "cuDNN_and_TF32": "pinned baseline runtime"},
        "source_sha256": sources,
        "preflight_three_levels": [
            "Verified V3 original, candidate seal, development decision, checkpoint, weights and RGB readback.",
            "Model and all controls fixed; predictions hashed and compared before labels. Prior test use is disclosed.",
            "No performance claims are made before scoring. All changes were chosen on development images.",
        ],
    })
    print("Verified course, candidate, and three RGB-only development readbacks. Inference uses test RGB only.", flush=True)
    evaluator.lock_predictions(TEST, model, head, config, splits["development"], splits["test"],
                               sha256_file(CANDIDATE / "model.json"))
    old_checks = verify_controls(splits["test"])
    write_json(TEST / "prediction_readback.json", {
        "checked_utc": utc_now(), "test_images": len(splits["test"]), "strength": config["strength"],
        "sealed_prediction_manifest_sha256": sha256_file(TEST / "predictions_frozen.json"),
        "historical_sealed_control_sha256": old_checks, "all_three_controls_identical": True,
        "gt_and_test_metrics_accessed": False,
    })
    print("Sealed 654 predictions and verified the three historical controls. Scoring is ready.", flush=True)


def score(splits, config, sources):
    protocol = read_json(TEST / "protocol.json")
    readback = read_json(TEST / "prediction_readback.json")
    assert protocol["source_sha256"] == sources
    assert readback["sealed_prediction_manifest_sha256"] == sha256_file(TEST / "predictions_frozen.json")
    assert readback["gt_and_test_metrics_accessed"] is False and readback["all_three_controls_identical"]
    assert not (TEST / "scoring_started.json").exists()
    assert verify_controls(splits["test"]) == readback["historical_sealed_control_sha256"]
    values, scenes = evaluator.score_locked_predictions(TEST, splits["test"], config)
    historical = read_json(HISTORICAL / "completion.json")["artifacts_sha256"]
    verify_files(HISTORICAL, historical)
    original = {(row["python_index"], row["method"]): row for row in read_csv(HISTORICAL / "per_image_metrics.csv")}
    new_controls = [row for row in read_csv(TEST / "per_image_metrics.csv") if row["method"] != "spatial_residual"]
    assert len(new_controls) == 654 * 3
    assert all(row == original[row["python_index"], row["method"]] for row in new_controls)
    _, scene_ids = np.unique(scenes, return_inverse=True)
    comparisons = {name: evaluator.compare(values[-1], reference, scene_ids)
                   for name, reference in zip(METHODS[:-1], values[:-1])}
    summary = {
        "images": len(splits["test"]), "scenes": len(set(scenes)), "strength": config["strength"],
        "architecture": config["architecture"], "model_sha256": sha256_file(CANDIDATE / "model.json"),
        "methods": {key: dict(zip(METRICS, val.tolist())) for key, val in zip(METHODS, values.mean(axis=1))},
        "spatial_vs_references": comparisons,
        "scope": "One supplementary evaluation on the previously used official NYU split.",
        "test_predictions_locked_before_gt": True, "test_fit_or_alignment": False,
        "prior_alpha_one_test_used_before_selection": True, "controls_equal_all_654_images": True,
    }
    verify_files(ROOT, sources)
    write_json(TEST / "summary.json", summary)
    write_json(TEST / "completion.json", {
        "status": "complete", "completed_utc": utc_now(),
        "artifacts_sha256": {path.name: sha256_file(path) for path in TEST.iterdir()},
    })
    for name, metrics in summary["methods"].items():
        print(name, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "score"))
    phase = parser.parse_args().phase
    official = load_nyu_splits()
    model_config, sources, samples = read_candidate(official["development"])
    if phase == "infer":
        infer(official, model_config, sources, samples)
    else:
        score(official, model_config, sources)
