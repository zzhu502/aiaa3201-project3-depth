"""Refit and evaluate the fixed alpha-0.75 recipe without historical caches."""

import argparse
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from common import METRICS, METHODS, ROOT, read_csv, read_json, sha256_file, utc_now, verify_files, write_json
import evaluate_nyu_spatial_residual_independent as evaluator
from extract_nyu_spatial_residual_independent import extract
from inspect_unidepth_sample import MANIFEST_PATH
from nyu_calibration import fit_scale, prepare_fit_data
from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample
from nyu_metrics import EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth
import run_nyu_spatial_residual_independent as spatial
from run_nyu_calibration import make_folds, read_strings
from run_nyu_camera_depth_independent import SampledAbsRel, camera_head, check_sampled_loss
from run_nyu_scale_tradeoff import save_csv


DATA_SHA256 = "2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa"
SPLIT_SHA256 = "6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee"
STRENGTH = 0.75
CAMERA_PIXELS = 4096
SEED_OFFSETS = (23, 29)
TRAINING_SEED = spatial.SEED + 1000
NETWORK_INPUT = {
    "shape": [1, 3, 490, 644],
    "dtype": "torch.float32",
    "cuda_autocast_enabled": True,
    "cuda_autocast_dtype": "torch.float16",
}


def model_settings():
    manifest = read_json(MANIFEST_PATH)
    checkpoint = manifest["checkpoint"]
    return {
        "source_commit": manifest["source_code"]["commit"],
        "checkpoint_revision": checkpoint["revision"],
        "checkpoint_sha256": {file["name"]: file["sha256"] for file in checkpoint["files"]},
        "network_input": NETWORK_INPUT,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": True,
        "cudnn_benchmark": False,
        "cudnn_deterministic": False,
    }


def local_review(directory, name, facts, logic, limits):
    write_json(directory / name, {
        "checked_utc": utc_now(),
        "1_source_facts": {"passed": True, "checks": facts},
        "2_logic": {"passed": True, "checks": logic},
        "3_unverified_information": {"passed_for_claims": True, "limits": limits},
    })


class DevelopmentInputs(spatial.Development):
    """Construct the trainer's arrays from the official development images."""

    def __init__(self, indices, scenes, features, prediction, truth, sampled_positions, sampled_pred, sampled_gt):
        self.indices = indices
        self.scenes = [scenes[index] for index in indices]
        self.location = {index: position for position, index in enumerate(indices)}
        self.features = spatial.torch.from_numpy(features).to(spatial.DEVICE)
        pools, variances = [], []
        for batch in self.features.split(spatial.BATCH):
            variance, pool = spatial.torch.var_mean(batch.float(), dim=(1, 2), correction=0)
            pools.append(pool)
            variances.append(variance)
        self.pooled = spatial.torch.cat(pools)
        self.variances = spatial.torch.cat(variances)
        self.prediction = spatial.torch.from_numpy(prediction).to(spatial.DEVICE)
        self.truth = spatial.torch.from_numpy(truth).to(spatial.DEVICE)
        self.sample_prediction = spatial.torch.from_numpy(sampled_pred.astype(np.float32)).to(spatial.DEVICE)
        self.sample_truth = spatial.torch.from_numpy(sampled_gt.astype(np.float32)).to(spatial.DEVICE)
        index, weight = spatial.bilinear_indices(sampled_positions)
        self.index = spatial.torch.from_numpy(index).to(spatial.DEVICE)
        self.weight = spatial.torch.from_numpy(weight).to(spatial.DEVICE)
        self.verify_interpolation(sampled_positions)


def development_inputs(indices):
    count = len(indices)
    model = evaluator.load_frozen_model(model_settings())
    features = np.empty((count, *spatial.GRID, spatial.FEATURE_COUNT), dtype=np.float16)
    prediction = np.empty((count, *IMAGE_SHAPE), dtype=np.float32)
    truth = np.empty_like(prediction)
    focal = np.empty(count)
    samples = np.empty((count, CAMERA_PIXELS), dtype=np.int64)
    sampled_pred = np.empty(samples.shape, dtype=np.float64)
    sampled_gt = np.empty_like(sampled_pred)
    fit_stats = []
    with h5py.File(DATA_PATH, "r") as source:
        scenes = read_strings(source, "scenes")
        for position, index in enumerate(indices):
            rgb, gt = read_nyu_sample(source, int(index))
            tile, intrinsics, depth = extract(model, rgb, NETWORK_INPUT)
            if not (np.isfinite(depth).all() and (depth > 0).all()):
                raise ValueError(f"Invalid original prediction for development image {index}.")
            features[position], prediction[position], truth[position] = tile, depth, gt
            fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
            if not (np.isfinite(intrinsics).all() and fx > 0 and fy > 0):
                raise ValueError(f"Invalid focal cue for development image {index}.")
            focal[position] = 0.5 * (np.log(fx / IMAGE_SHAPE[1]) + np.log(fy / IMAGE_SHAPE[0]))
            p = depth[EVAL_CROP].astype(np.float64).ravel()
            g = gt[EVAL_CROP].astype(np.float64).ravel()
            valid = np.flatnonzero(np.isfinite(g) & (g > MIN_DEPTH_M) & (g < MAX_DEPTH_M))
            chosen = np.random.default_rng(spatial.SEED + index).choice(valid, CAMERA_PIXELS, replace=False)
            samples[position], sampled_gt[position] = chosen, g[chosen]
            # Preserve the historical sampling cache's log encoding and readback.
            sampled_pred[position] = 3 * np.exp(np.log(p[chosen] / 3))
            fit_stats.append(prepare_fit_data(depth, gt))
            if (position + 1) % 100 == 0:
                print(f"Regenerated inputs for {position + 1}/{count} development images.", flush=True)
    del model
    spatial.torch.cuda.empty_cache()
    spatial.torch.use_deterministic_algorithms(True)
    training = DevelopmentInputs(
        indices, scenes, features, prediction, truth, samples[:, :spatial.PIXELS],
        sampled_pred[:, :spatial.PIXELS], sampled_gt[:, :spatial.PIXELS],
    )
    loss = SampledAbsRel(sampled_pred, sampled_gt)
    check_sampled_loss(loss, sampled_pred, sampled_gt)
    return training, scenes, focal, fit_stats, loss


def fit_scales(fit_stats, loss, focal, fit_positions):
    scale = fit_scale([fit_stats[index] for index in fit_positions], "absrel_unclipped")["scale"]
    camera_scales, _, camera = camera_head(loss, focal, fit_positions, scale)
    return scale, spatial.torch.from_numpy(camera_scales).to(spatial.DEVICE), camera


def development_comparison(training, scenes, focal, fit_stats, loss, output, *, eval_blur=False):
    folds = make_folds(training.indices.tolist(), scenes)
    labels = ("global_B", "camera_scale", "seed1_alpha_1", "seed1_alpha_075", "seed2_alpha_1", "seed2_alpha_075")
    metrics = np.full((len(labels), len(training.indices), len(METRICS)), np.nan)
    fold_by_image = np.full(len(training.indices), -1)
    blur_rows = []
    if eval_blur:
        from evaluate_dev_blur import (
            BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, GE_DN_THRESHOLD,
            aggregate_blur_rows, evaluate_single_image_blur, write_csv as write_blur_csv,
        )
        from render_nyu_background_blur import BLUR_SIGMA_PX, BLUR_TRUNCATE, SHARP_LIMIT_M, TRANSITION_M
        dev_set = {int(i) for i in training.indices.tolist()}
        test_set = {int(i) for i in load_nyu_splits()["test"].tolist()}
        assert not (dev_set & test_set)
    for fold in folds:
        number = fold["fold"]
        fit = training.positions(fold["fit_indices"])
        val = training.positions(fold["validation_indices"])
        val_positions = val.cpu().numpy()
        assert (fold_by_image[val_positions] == -1).all()
        fold_by_image[val_positions] = number
        scale, camera_scales, camera = fit_scales(fit_stats, loss, focal, fit.cpu().numpy())
        fold["global_B_scale"], fold["camera"] = scale, camera
        metrics[0, val_positions] = spatial.score(training, val, spatial.torch.full_like(camera_scales, scale))[0]
        metrics[1, val_positions] = spatial.score(training, val, camera_scales)[0]
        for seed_index, offset in enumerate(SEED_OFFSETS):
            seed = spatial.SEED + 100 * number + offset
            head, _ = spatial.train_head(training, fit, camera_scales, "mlp_field", seed)
            for strength_index, strength in enumerate((1.0, STRENGTH)):
                row = 2 + 2 * seed_index + strength_index
                metrics[row, val_positions] = spatial.score(training, val, camera_scales, head, strength)[0]
            if eval_blur and seed_index == 0:
                cam_cpu = camera_scales.cpu().numpy()
                with h5py.File(DATA_PATH, "r") as source:
                    for batch, pred_sp, gt_batch in spatial.prediction_batches(
                        training, val, camera_scales, head, STRENGTH
                    ):
                        raw_batch = training.prediction[batch].cpu().numpy()
                        sp_batch = pred_sp.cpu().numpy()
                        gt_np = gt_batch.cpu().numpy()
                        for pos_t, raw_img, sp_img, gt_img in zip(batch.tolist(), raw_batch, sp_batch, gt_np):
                            idx = int(training.indices[pos_t])
                            assert idx in dev_set and idx not in test_set
                            rgb, _ = read_nyu_sample(source, idx)
                            raw64 = raw_img.astype(np.float64)
                            cam_s = float(cam_cpu[pos_t])
                            depths = {
                                "raw": raw64,
                                "global_B": raw64 * float(scale),
                                "camera_scale": raw64 * cam_s,
                                "spatial_075": sp_img.astype(np.float64),
                            }
                            blur_rows.append(evaluate_single_image_blur(
                                rgb, gt_img.astype(np.float64), depths,
                                index=idx, fold=number, scene=training.scenes[pos_t],
                                strict_b_scale=float(scale), camera_scale=cam_s,
                            ))
            del head
        print(f"Regenerated paired development results for scene fold {number + 1}/5.", flush=True)
    assert np.isfinite(metrics).all() and (fold_by_image >= 0).all()
    if eval_blur:
        blur_rows.sort(key=lambda r: r["python_index"])
        assert [r["python_index"] for r in blur_rows] == training.indices.tolist()
        agg = aggregate_blur_rows(blur_rows)
        blur_dir = output / "dev_blur_eval"
        blur_dir.mkdir(exist_ok=False)
        csv_path = blur_dir / "per_image.csv"
        write_blur_csv(csv_path, blur_rows)
        summary_path = blur_dir / "summary.json"
        write_json(summary_path, {
            "created_utc": utc_now(),
            "scope": "Out-of-fold background blur evaluated during clean-output development reproduction (seed 1, alpha=0.75).",
            "images": agg["images"], "scenes": agg["scenes"], "folds": agg["folds"],
            "data_access_provenance": {
                "test_indices_read_for_exclusion_only": True,
                "full_mat_container_hashed_for_integrity": True,
                "test_gt_or_rgb_slices_read": False,
            },
            "renderer_parameters": {
                "sharp_limit_m": SHARP_LIMIT_M, "transition_width_m": TRANSITION_M,
                "gaussian_sigma_px": BLUR_SIGMA_PX, "gaussian_truncate": BLUR_TRUNCATE,
                "gaussian_boundary_mode": "reflect",
            },
            "evaluation_mask": {
                "crop_yx": [EVAL_CROP[0].start, EVAL_CROP[0].stop, EVAL_CROP[1].start, EVAL_CROP[1].stop],
                "gt_depth_m_exclusive": [MIN_DEPTH_M, MAX_DEPTH_M],
                "ge_dn_threshold": GE_DN_THRESHOLD,
            },
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
            "gt_blur_context": agg["gt_blur_context"],
            "methods": agg["methods"],
            "paired_comparisons": agg["paired_comparisons"],
            "hypothesis_check": agg["hypothesis_check"],
            "per_image_csv_sha256": sha256_file(csv_path),
        })
        write_json(blur_dir / "completion.json", {
            "status": "complete",
            "artifacts_sha256": {p.name: sha256_file(p) for p in (csv_path, summary_path)},
        })
        print(f"Saved clean-reproduction out-of-fold blur evaluation to {blur_dir}", flush=True)
    rows = [
        {"python_index": int(index), "scene": training.scenes[pos], "fold": int(fold_by_image[pos]),
         "method": label, **dict(zip(METRICS, metrics[row, pos].tolist()))}
        for pos, index in enumerate(training.indices) for row, label in enumerate(labels)
    ]
    save_csv(output / "development_per_image.csv", rows)
    write_json(output / "folds.json", folds)
    worst_count = int(np.ceil(0.1 * len(training.indices)))
    tail = np.sort(metrics[:, :, 0] - metrics[1, :, 0], axis=1)[:, -worst_count:].mean(axis=1)
    write_json(output / "development_summary.json", {
        "images": len(training.indices), "scenes": len(set(training.scenes)),
        "scope": "Refit fixed spatial recipe and compare two strengths on the original scene folds and paired seeds.",
        "methods": {label: dict(zip(METRICS, m)) for label, m in zip(labels, metrics.mean(axis=1).tolist())},
        "worst_absrel_count_vs_camera": worst_count,
        "worst_absrel_mean_increase_vs_camera": dict(zip(labels, tail.tolist())),
        "fixed_strength": STRENGTH,
    })


def develop(run, indices, *, eval_blur=False):
    run.mkdir(parents=True, exist_ok=False)
    output = run / "development"
    output.mkdir()
    if sha256_file(DATA_PATH) != DATA_SHA256 or sha256_file(SPLIT_PATH) != SPLIT_SHA256:
        raise ValueError("NYU source or official split SHA-256 differs from the pinned input.")
    settings = model_settings()
    spatial.torch.set_num_threads(2)
    spatial.torch.use_deterministic_algorithms(False)
    training, scenes, focal, fit_stats, loss = development_inputs(indices)
    development_comparison(training, scenes, focal, fit_stats, loss, output, eval_blur=eval_blur)
    full_fit = np.arange(len(indices))
    scale, camera_scales, camera = fit_scales(fit_stats, loss, focal, full_fit)
    positions = training.positions(indices)
    head, training_loss = spatial.train_head(training, positions, camera_scales, "mlp_field", TRAINING_SEED)
    frozen = run / "model"
    frozen.mkdir()
    weights = frozen / "spatial_weights.npz"
    spatial.persist_model(weights, head, training, positions[:3])
    write_json(frozen / "model.json", {
        "frozen_at_utc": utc_now(), "fit_split": "development", "fit_indices": indices.tolist(),
        "architecture": "mlp_field", "strength": STRENGTH, "head_parameters": spatial.count_parameters(head),
        "weights": weights.name, "weights_sha256": sha256_file(weights),
        "camera": camera, "global_B": {"scale": scale}, "settings": settings, **settings,
        "residual_training": {
            "seed": TRAINING_SEED, "epochs": spatial.EPOCHS, "fit_loss_by_epoch": training_loss,
            "pixels_per_image": spatial.PIXELS, "learning_rate": spatial.LR,
            "weight_decay": spatial.WEIGHT_DECAY, "residual_penalty": spatial.RESIDUAL_PENALTY,
        },
        "development_summary_sha256": sha256_file(output / "development_summary.json"),
        "data_sha256": DATA_SHA256, "split_sha256": SPLIT_SHA256,
    })
    seal_model = {path.name: sha256_file(path) for path in frozen.iterdir()}
    seal_development = {path.relative_to(output).as_posix(): sha256_file(path) for path in output.rglob("*") if path.is_file()}
    verify_files(frozen, seal_model)
    verify_files(output, seal_development)
    write_json(frozen / "completion.json", {
        "status": "frozen", "artifacts_sha256": seal_model, "development_sha256": seal_development,
    })
    local_review(run, "development_review.json",
                 "Pinned NYU files, official fold checks, checkpoint digests, sampled loss checks and reloaded model weights.",
                 "Each development image is scored in its held-out scene fold. Both strengths share fitted weights within each seed.",
                 "This rerun refits the fixed recipe. Its paired comparison covers strengths 1.0 and 0.75, and hardware can affect exact values.")


def read_model(run, development):
    frozen = run / "model"
    seal = read_json(frozen / "completion.json")
    assert seal["status"] == "frozen"
    verify_files(frozen, seal["artifacts_sha256"])
    verify_files(run / "development", seal["development_sha256"])
    config = read_json(frozen / "model.json")
    assert config["fit_indices"] == development.tolist() and config["strength"] == STRENGTH
    assert config["split_sha256"] == SPLIT_SHA256 == sha256_file(SPLIT_PATH)
    assert config["data_sha256"] == DATA_SHA256 == sha256_file(DATA_PATH)
    return config, seal["artifacts_sha256"]["model.json"]


def infer(run, splits):
    config, model_hash = read_model(run, splits["development"])
    spatial.torch.set_num_threads(2)
    spatial.torch.use_deterministic_algorithms(False)
    model = evaluator.load_frozen_model(config["settings"])
    head = evaluator.load_head(run / "model", config)
    test = run / "nyu_test_075"
    test.mkdir(exist_ok=False)
    evaluator.lock_predictions(test, model, head, config, splits["development"], splits["test"], model_hash)
    seal_path = test / "predictions_frozen.json"
    seal = read_json(seal_path)
    verify_files(test, seal["artifacts_sha256"])
    rows = read_csv(test / "prediction_manifest.csv")
    assert [int(row["python_index"]) for row in rows] == splits["test"].tolist()
    assert seal["frozen_model_sha256"] == model_hash and not seal["test_gt_or_historical_metrics_read"]
    assert datetime.fromisoformat(config["frozen_at_utc"]) < datetime.fromisoformat(seal["locked_at_utc"])
    write_json(test / "prediction_readback.json", {
        "checked_utc": utc_now(), "test_images": len(rows), "strength": STRENGTH,
        "sealed_prediction_manifest_sha256": sha256_file(seal_path),
        "gt_and_test_metrics_accessed": False,
    })
    local_review(test, "inference_review.json", "Verified all official test IDs and sealed array hashes.",
                 "The RGB-only prediction seal references the frozen development model and precedes scoring.",
                 "Latency describes this run. Scoring has not been performed at this stage.")


def score(run, splits):
    config, model_hash = read_model(run, splits["development"])
    test = run / "nyu_test_075"
    seal_path = test / "predictions_frozen.json"
    seal = read_json(seal_path)
    readback = read_json(test / "prediction_readback.json")
    assert not readback["gt_and_test_metrics_accessed"]
    assert readback["sealed_prediction_manifest_sha256"] == sha256_file(seal_path)
    assert seal["frozen_model_sha256"] == model_hash
    assert seal["frozen_global_B_scale"] == config["global_B"]["scale"]
    verify_files(test, seal["artifacts_sha256"])
    rows = read_csv(test / "prediction_manifest.csv")
    indices = splits["test"].tolist()
    assert [int(row["python_index"]) for row in rows] == indices
    raw, corrected = (np.load(test / f"{name}_prediction.npy", mmap_mode="r", allow_pickle=False)
                      for name in ("raw", "spatial_residual"))
    assert raw.shape == corrected.shape == (len(indices), *IMAGE_SHAPE)
    assert raw.dtype == np.float32 and corrected.dtype == np.float64
    write_json(test / "scoring_started.json", {
        "created_utc": utc_now(), "predictions_frozen_sha256": sha256_file(seal_path),
    })
    values = np.empty((len(METHODS), len(indices), len(METRICS)))
    records = []
    with h5py.File(DATA_PATH, "r") as source:
        scenes = read_strings(source, "scenes")
        test_scenes = [scenes[index] for index in indices]
        assert not set(test_scenes) & {scenes[index] for index in splits["development"]}
        for pos, (index, row) in enumerate(zip(indices, rows)):
            truth = source["depths"][index].T
            raw64 = raw[pos].astype(np.float64)
            predictions = (raw[pos], raw64 * config["global_B"]["scale"],
                           raw64 * float(row["camera_scale"]), corrected[pos])
            for j, (method, prediction) in enumerate(zip(METHODS, predictions)):
                metrics = evaluate_nyu_depth(prediction, truth)
                values[j, pos] = [metrics[key] for key in METRICS]
                records.append({"python_index": index, "scene": scenes[index], "method": method, **metrics})
    save_csv(test / "per_image_metrics.csv", records)
    reopened = read_csv(test / "per_image_metrics.csv")
    assert len(reopened) == len({(row["method"], row["python_index"]) for row in reopened}) == len(indices) * len(METHODS)
    for j, method in enumerate(METHODS):
        selected = [row for row in reopened if row["method"] == method]
        assert [int(row["python_index"]) for row in selected] == indices
        assert np.array_equal(values[j], [[float(row[key]) for key in METRICS] for row in selected])
    _, scene_ids = np.unique(test_scenes, return_inverse=True)
    summary = {
        "images": len(indices), "scenes": len(set(test_scenes)), "strength": STRENGTH,
        "model_sha256": model_hash,
        "methods": {key: dict(zip(METRICS, mean)) for key, mean in zip(METHODS, values.mean(axis=1).tolist())},
        "spatial_vs_references": {
            method: evaluator.compare(values[-1], reference, scene_ids)
            for method, reference in zip(METHODS[:-1], values[:-1])
        },
        "scope": "Clean-output refit and evaluation of the fixed recipe on the previously used official split.",
        "test_predictions_locked_before_gt": True, "test_fit_or_alignment": False,
    }
    write_json(test / "summary.json", summary)
    local_review(test, "scoring_review.json",
                 "Read back 2,616 unique metric rows and verified identical per-image values after CSV serialization.",
                 "The four predictions share each image's ground-truth mask and course scorer. Estimates are equal-weight image means.",
                 "A reproduction on the same official split. This measures repeatability of the recipe on this system.")
    write_json(test / "completion.json", {
        "status": "complete", "artifacts_sha256": {p.name: sha256_file(p) for p in test.iterdir()},
    })
    print(summary["methods"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "infer", "score"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--eval-blur",
        action="store_true",
        help="During `develop`, also render and evaluate out-of-fold background blur on all 795 development images.",
    )
    args = parser.parse_args()
    spatial.require_runtime()
    run = (ROOT / args.output_dir).resolve()
    splits = load_nyu_splits()
    if args.phase == "develop":
        develop(run, splits["development"], eval_blur=args.eval_blur)
    elif args.phase == "infer":
        infer(run, splits)
    else:
        score(run, splits)


if __name__ == "__main__":
    main()
