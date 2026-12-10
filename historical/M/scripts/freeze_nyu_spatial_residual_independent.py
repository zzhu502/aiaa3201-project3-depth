"""Choose a fixed spatial head on development scenes, then fit and freeze it."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from inspect_unidepth_sample import MANIFEST_PATH, read_json, sha256_file
from nyu_data import ROOT, SPLIT_PATH, load_nyu_splits
from nyu_metrics import EVAL_CROP
from run_nyu_camera_depth_independent import SampledAbsRel, camera_head, load_inputs
from run_nyu_spatial_residual_independent import (
    BASE, BATCH, DEVICE, EPOCHS, LR, METRICS, OPTIONS, OUTPUT, PIXELS, PRIOR_RUN,
    RESIDUAL_PENALTY, SCORE_SIGN, SEED, TOLERANCE, WEIGHT_DECAY, Development,
    checked_file, count_parameters, persist_model, require_runtime, scales_for_camera,
    score, torch, train_head, verify_fold,
)
from run_nyu_scale_tradeoff import save_csv, save_json


FINAL = OUTPUT / "final_frozen"
FEATURES = OUTPUT / "development_features"
GLOBAL_B = BASE / "calibration_final/frozen_scale.json"
COURSE = ROOT / "instruction&requirement/Project_3__Monocular_Metric_Depth_Estimation_and_Video_Consistency.pdf"
COURSE_SHA256 = "ea65076917e87febb0c3c67773b9fc6edf304e2821a74266a03f22ef33abc226"
SPATIAL_OPTIONS = tuple((arch, strength) for arch, strength in OPTIONS if arch != "pooled")
REFERENCES = ("global_B", "camera_scale")
METHODS = (*REFERENCES, *[f"{arch}:{strength:g}" for arch, strength in SPATIAL_OPTIONS])
FULL_FIT_SEED = SEED + 1000


def verify_completed_experiments():
    """Check the independently developed variants and the course PDF used for review."""
    assert sha256_file(COURSE) == COURSE_SHA256
    names = (
        "flip_global_independent_20261115", "power_global_independent_20261115_cv",
        "camera_scale_independent_20261115", "camera_depth_independent_20261115_nested",
        "spatial_residual_independent_20261115/development_features",
        "spatial_residual_independent_20261115/nested_cv",
    )
    manifests = {}
    for name in names:
        directory = BASE / name
        manifest = read_json(directory / "completion.json")
        for file in manifest["artifacts_sha256"]:
            checked_file(directory, file)
        verification_file = "summary.json" if directory == FEATURES else "verification.json"
        verification = read_json(directory / verification_file)
        flags = [v for k, v in verification.items() if k.startswith("test_") and k.endswith("_read")]
        assert flags and all(flag is False for flag in flags), directory
        path = directory / "completion.json"
        manifests[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    return {
        "conclusion": "Eligible as one custom lightweight Part 3 refinement under V3.",
        "course_pdf_sha256": COURSE_SHA256,
        "strict_5_3b": "Only the original frozen global scalar calibration is submitted as the strict-B reference.",
        "other_experiments": "Flip fusion, power calibration, focal scale, depth-statistics scale and residual heads are custom variants or ablations.",
        "authority": "V3 p.2 Method Flexibility/Fair Comparison; p.3 §5.2.1; p.4 §5.3 and §6.1; p.5 §6.2.",
        "prediction": "Single pinned pretrained RGB-only metric model. Fixed learned corrections are part of inference, with no evaluation-time depth alignment.",
        "submission_scope": "Spatial residual with its camera component is one Part 3 method. The uncorrected pretrained model remains the Part 2 baseline.",
        "scope": "Review pertains to the NYU improvement and its evaluation, not the full course package.",
        "manifests_verified_sha256": manifests,
    }


def validate_baseline(indices):
    baseline = read_json(BASE / "development_baseline/run_info.json")
    global_b = read_json(GLOBAL_B)
    assert global_b["status"] == "frozen" and global_b["fit_split"] == "development"
    assert global_b["fit_images"] == len(indices) == 795
    assert global_b["python_indices"] == indices.tolist()
    assert global_b["test_depth_or_predictions_read"] is False
    assert global_b["model_source_commit"] == baseline["source_commit"]
    assert global_b["checkpoint_revision"] == baseline["checkpoint_revision"]
    assert global_b["scale"] == float.fromhex(global_b["scale_hex"]) > 0
    return baseline, global_b


def select_fixed(data, focal, folds, historical, output):
    scores = np.full((len(METHODS), len(data.indices), len(METRICS)), np.nan)
    fold_ids = np.full(len(data.indices), -1)
    maximum = np.zeros(len(METRICS))
    scopes = []
    for fold in folds:
        number = fold["fold"]
        fit_ids, val_ids = fold["fit_indices"], fold["validation_indices"]
        verify_fold(data, fit_ids, val_ids, set(data.indices))
        assert len(fit_ids) == 636 and len(val_ids) == 159
        fit, val = data.positions(fit_ids), data.positions(val_ids)
        positions = val.cpu().numpy()
        assert (fold_ids[positions] == -1).all()
        fold_ids[positions] = number
        assert all(int(historical[i, "global_B"]["fold"]) == number for i in val_ids)
        scale_b = torch.full_like(torch.from_numpy(focal).to(DEVICE), fold["global_B_fit"]["scale"])
        scale_camera = scales_for_camera(focal, fold["camera_reference"])
        for j, (method, scale) in enumerate(zip(REFERENCES, (scale_b, scale_camera))):
            result, error = score(data, val, scale)
            expected = np.array([[float(historical[i, method][k]) for k in METRICS] for i in val_ids])
            assert np.allclose(result, expected, rtol=0, atol=1e-12)
            scores[j, positions] = result
            maximum = np.maximum(maximum, error)
        history = {}
        seed = SEED + 100 * number + 23
        for arch in dict.fromkeys(arch for arch, _ in SPATIAL_OPTIONS):
            head, losses = train_head(data, fit, scale_camera, arch, seed)
            history[arch] = {"seed": seed, "fit_loss_by_epoch": losses, "parameters": count_parameters(head)}
            for j, (architecture, strength) in enumerate(SPATIAL_OPTIONS, start=2):
                if architecture == arch:
                    result, error = score(data, val, scale_camera, head, strength)
                    scores[j, positions] = result
                    maximum = np.maximum(maximum, error)
        scopes.append({"fold": number, "fit_indices": fit_ids, "validation_indices": val_ids, "training": history})
        print(f"Fixed-candidate development validation fold {number + 1}/5 complete.", flush=True)
    assert (fold_ids >= 0).all() and np.isfinite(scores).all()
    means = scores.mean(axis=1)
    rows = []
    for position, index in enumerate(data.indices):
        for j, method in enumerate(METHODS):
            rows.append({"python_index": int(index), "scene": data.scenes[position], "fold": int(fold_ids[position]),
                         "method": method, **dict(zip(METRICS, scores[j, position].tolist()))})
    assert len(rows) == len({(row["method"], row["python_index"]) for row in rows}) == 4770
    save_csv(output / "development_per_image.csv", rows)
    save_json(output / "development_folds.json", scopes)
    viable = [
        j for j in range(2, len(METHODS))
        if np.all((means[j] - means[0]) * SCORE_SIGN > TOLERANCE) and means[j, 0] < means[1, 0] - TOLERANCE
    ]
    if not viable:
        raise RuntimeError("No fixed spatial head satisfies the development comparison rule")
    best = min(means[j, 0] for j in viable)
    winner = next(j for j in viable if means[j, 0] <= best + TOLERANCE)
    architecture, strength = SPATIAL_OPTIONS[winner - 2]
    selected = {
        "selected": METHODS[winner], "architecture": architecture, "strength": strength,
        "eligible": [METHODS[j] for j in viable],
        "metrics": {method: dict(zip(METRICS, row.tolist())) for method, row in zip(METHODS, means)},
        "max_batched_score_error_vs_course_evaluator": dict(zip(METRICS, maximum.tolist())),
        "all_795_development_images_scored_once_per_method": True,
        "test_rgb_gt_predictions_or_metrics_read": False,
    }
    save_json(output / "selection.json", selected)
    return selected


def fit_full_camera(data, baseline_scale, focal):
    _, indices, old_focal, sample_pos, pred, gt = load_inputs()
    assert np.array_equal(indices, data.indices) and np.array_equal(old_focal, focal)
    for start in range(0, len(indices), BATCH):
        batch = slice(start, start + BATCH)
        take = torch.from_numpy(sample_pos[batch]).to(DEVICE)
        for actual, cached in ((data.prediction, pred), (data.truth, gt)):
            observed = actual[batch, EVAL_CROP[0], EVAL_CROP[1]].flatten(1).gather(1, take)
            assert torch.equal(observed, torch.from_numpy(cached[batch].astype(np.float32)).to(DEVICE))
    loss = SampledAbsRel(pred, gt)
    scales, _, camera = camera_head(loss, focal, np.arange(len(indices)), baseline_scale)
    return torch.from_numpy(scales).to(DEVICE), camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=FINAL)
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if not args.execute:
        print(f"Use --execute to create {output}")
        return
    require_runtime()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    compliance = verify_completed_experiments()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "compliance.json", compliance)
    sources = [
        Path(__file__).resolve(), GLOBAL_B, COURSE, SPLIT_PATH, MANIFEST_PATH,
        FEATURES / "completion.json", BASE / "development_baseline/run_info.json",
        BASE / "development_baseline/per_image_metrics.csv",
        checked_file(PRIOR_RUN, "features.npz"), checked_file(PRIOR_RUN, "outer_folds.json"),
        checked_file(PRIOR_RUN, "per_image_metrics.csv"),
        *[ROOT / "scripts" / name for name in (
            "evaluate_nyu_spatial_residual_independent.py", "run_nyu_spatial_residual_independent.py",
            "extract_nyu_spatial_residual_independent.py", "extract_nyu_encoder_features.py",
            "run_nyu_camera_depth_independent.py", "nyu_metrics.py", "nyu_data.py",
            "run_nyu_scale_tradeoff.py", "run_nyu_calibration.py", "nyu_runtime.py",
            "inspect_unidepth_sample.py",
        )],
    ]
    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources}
    save_json(output / "development_protocol.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "Compare four fixed spatial configurations on the existing 5 scene folds. "
                     "Require improvement over B on all three metrics and over the camera head on AbsRel. "
                     "Choose lowest AbsRel. Within 1e-6 prefer fewer parameters and then lower strength.",
        "candidates": SPATIAL_OPTIONS,
        "development_only": True,
        "full_fit_seed": FULL_FIT_SEED,
        "scope": "Fit the retained two-parameter camera model and selected residual head on all 795 images.",
        "source_sha256": hashes,
    })
    indices = load_nyu_splits()["development"]
    baseline, global_b = validate_baseline(indices)
    data = Development(FEATURES)
    with np.load(checked_file(PRIOR_RUN, "features.npz"), allow_pickle=False) as cache:
        assert np.array_equal(cache["indices"], indices)
        focal = cache["focal"]
    with checked_file(PRIOR_RUN, "per_image_metrics.csv").open(encoding="utf-8", newline="") as stream:
        historical = {(int(row["python_index"]), row["method"]): row for row in csv.DictReader(stream)}
    selected = select_fixed(data, focal, read_json(checked_file(PRIOR_RUN, "outer_folds.json")), historical, output)
    print(f"Selected {selected['selected']} from development only.", flush=True)
    camera_scale, camera_params = fit_full_camera(data, global_b["scale"], focal)
    all_positions = data.positions(indices)
    head, history = train_head(data, all_positions, camera_scale, selected["architecture"], FULL_FIT_SEED)
    checkpoint = output / "spatial_weights.npz"
    persist_model(checkpoint, head, data, all_positions[:3])
    assert all(sha256_file(ROOT / path) == digest for path, digest in hashes.items())
    save_json(output / "model.json", {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "fit_split": "development", "fit_indices": indices.tolist(), "fit_images": len(indices),
        "architecture": selected["architecture"], "strength": selected["strength"],
        "head_parameters": count_parameters(head), "weights": checkpoint.name,
        "weights_sha256": sha256_file(checkpoint),
        "camera": camera_params, "camera_fit_pixels_per_image": 4096,
        "global_B": {"scale": global_b["scale"], "source": GLOBAL_B.relative_to(ROOT).as_posix(),
                     "sha256": hashes[GLOBAL_B.relative_to(ROOT).as_posix()]},
        "residual_training": {"seed": FULL_FIT_SEED, "epochs": EPOCHS, "pixels_per_image": PIXELS,
                              "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                              "residual_penalty": RESIDUAL_PENALTY, "fit_loss_by_epoch": history},
        "network_input": baseline["network_input"], "checkpoint_revision": baseline["checkpoint_revision"],
        "source_commit": baseline["source_commit"], "test_rgb_gt_predictions_or_metrics_read": False,
        "wall_seconds": time.perf_counter() - started,
    })
    save_json(output / "completion.json", {
        "status": "frozen",
        "artifacts_sha256": {path.name: sha256_file(path) for path in output.iterdir()},
    })
    print("Frozen model and both comparisons recorded. No test data read.", flush=True)


if __name__ == "__main__":
    main()
