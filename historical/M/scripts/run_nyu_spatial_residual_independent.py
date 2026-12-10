"""Nested development validation of a coarse log-depth residual on frozen features."""

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extract_nyu_spatial_residual_independent import FEATURE_COUNT, GRID, OUTPUT
from inspect_unidepth_sample import read_json, sha256_file
from nyu_data import DATA_PATH, ROOT, SPLIT_PATH, load_nyu_splits
from nyu_metrics import (
    DELTA1_THRESHOLD, EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth,
)
from nyu_runtime import require_runtime
from run_nyu_calibration import read_strings
from run_nyu_camera_depth_independent import METRICS, TOLERANCE, SAMPLING_RUN, checked_file, compare
from run_nyu_scale_tradeoff import BASE, read_pair, read_rows, save_csv, save_json


PRIOR_RUN = BASE / "camera_depth_independent_20261115_nested"
METHODS = ("global_B", "camera_scale", "camera_depth_statistics", "pooled_residual", "spatial_residual")
ARCHITECTURES = ("pooled", "linear_field", "mlp_field")
STRENGTHS = (.5, 1.)
MAX_LOG_RESIDUAL = .25
PIXELS = 2048
BATCH = 16
EPOCHS = 20
LR = .001
WEIGHT_DECAY = .01
RESIDUAL_PENALTY = .15
SEED = 20261115
SCORE_SIGN = np.array([-1., -1., 1.])
DEVICE = torch.device("cuda:0")


def bilinear_indices(positions):
    """Coordinates for sampling an aligned corner-free bilinear upsample."""
    height, width = IMAGE_SHAPE
    grid_height, grid_width = GRID
    crop_width = EVAL_CROP[1].stop - EVAL_CROP[1].start
    y = positions // crop_width + EVAL_CROP[0].start
    x = positions % crop_width + EVAL_CROP[1].start
    y = np.clip((y + .5) * grid_height / height - .5, 0, grid_height - 1)
    x = np.clip((x + .5) * grid_width / width - .5, 0, grid_width - 1)
    top, left = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    bottom, right = np.minimum(top + 1, grid_height - 1), np.minimum(left + 1, grid_width - 1)
    dy, dx = y - top, x - left
    index = np.stack((
        top * grid_width + left, top * grid_width + right,
        bottom * grid_width + left, bottom * grid_width + right,
    ), axis=1)
    weight = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx), axis=1)
    return index, weight.astype(np.float32)


def sample_grid(grid, index, weight):
    pixels = grid.flatten(1).gather(1, index.flatten(1)).reshape_as(weight)
    return (pixels * weight).sum(dim=1)


def upsample(grid):
    return F.interpolate(grid[:, None], size=IMAGE_SHAPE, mode="bilinear", align_corners=False)[:, 0]


class Development:
    def __init__(self, features_dir):
        rows = read_rows("development")
        self.indices = np.array([int(row["python_index"]) for row in rows])
        assert np.array_equal(self.indices, load_nyu_splits()["development"])
        assert np.array_equal(self.indices, np.load(checked_file(features_dir, "indices.npy")))
        self.location = {index: position for position, index in enumerate(self.indices)}
        features = np.load(checked_file(features_dir, "features.npy"), allow_pickle=False)
        assert features.shape == (795, *GRID, FEATURE_COUNT) and features.dtype == np.float16
        self.features = torch.from_numpy(features).to(DEVICE)
        del features

        pools, variances = [], []
        for batch in self.features.split(BATCH):
            variance, pooled = torch.var_mean(batch.float(), dim=(1, 2), correction=0)
            pools.append(pooled)
            variances.append(variance)
        self.pooled = torch.cat(pools)
        self.variances = torch.cat(variances)

        with np.load(checked_file(SAMPLING_RUN, "training_samples.npz"), allow_pickle=False) as cache:
            assert np.array_equal(self.indices, cache["indices"])
            sampled_positions = cache["crop_flat_positions"][:, :PIXELS].copy()
            sampled_prediction = 3. * np.exp(cache["log_prediction_over_3"][:, :PIXELS])
            sampled_truth = cache["gt"][:, :PIXELS].copy()
        self.sample_prediction = torch.from_numpy(sampled_prediction.astype(np.float32)).to(DEVICE)
        self.sample_truth = torch.from_numpy(sampled_truth.astype(np.float32)).to(DEVICE)
        index, weight = bilinear_indices(sampled_positions)
        self.index = torch.from_numpy(index).to(DEVICE)
        self.weight = torch.from_numpy(weight).to(DEVICE)
        self.verify_interpolation(sampled_positions)

        pred = np.empty((len(rows), *IMAGE_SHAPE), dtype=np.float32)
        truth = np.empty_like(pred)
        with h5py.File(DATA_PATH, "r") as source:
            scenes = read_strings(source, "scenes")
            self.scenes = [scenes[int(index)] for index in self.indices]
            for position, row in enumerate(rows):
                pred[position], truth[position] = read_pair(source, "development", row)
                positions = sampled_positions[position]
                assert np.allclose(
                    pred[position][EVAL_CROP].ravel()[positions], sampled_prediction[position],
                    rtol=1e-14, atol=0.,
                )
                assert np.array_equal(
                    truth[position][EVAL_CROP].ravel()[positions], sampled_truth[position]
                )
        self.prediction = torch.from_numpy(pred).to(DEVICE)
        self.truth = torch.from_numpy(truth).to(DEVICE)
        print("Verified dense features, original predictions, GT and fitting samples for 795 images.", flush=True)

    def positions(self, indices):
        return torch.tensor([self.location[i] for i in indices], dtype=torch.long, device=DEVICE)

    def verify_interpolation(self, positions):
        coarse = np.sin(np.arange(3 * math.prod(GRID))).astype(np.float32).reshape(3, *GRID)
        grid = torch.from_numpy(coarse).to(DEVICE)
        sampled = sample_grid(grid, self.index[:3], self.weight[:3])
        dense = upsample(grid)[:, EVAL_CROP[0], EVAL_CROP[1]].flatten(1)
        pixel = torch.from_numpy(positions[:3]).to(DEVICE)
        maximum = (sampled - dense.gather(1, pixel)).abs().max().item()
        assert maximum < 1e-5, maximum
        self.interpolation_max_difference = maximum


class ResidualHead(nn.Module):
    def __init__(self, architecture, pooled_mean, pooled_std, local_std):
        super().__init__()
        self.architecture = architecture
        self.register_buffer("pooled_mean", pooled_mean)
        self.register_buffer("pooled_std", pooled_std)
        self.register_buffer("local_std", local_std)
        self.global_head = nn.Linear(FEATURE_COUNT, 1)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)
        self.local_head = None
        if architecture == "linear_field":
            self.local_head = nn.Linear(FEATURE_COUNT, 1, bias=False)
            nn.init.zeros_(self.local_head.weight)
        elif architecture == "mlp_field":
            self.local_head = nn.Sequential(nn.Linear(FEATURE_COUNT, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))
            nn.init.zeros_(self.local_head[-1].weight)

    def forward(self, tiles, pooled):
        global_scale = self.global_head(((pooled - self.pooled_mean) / self.pooled_std).clamp(-6, 6))
        field = global_scale[:, :, None]
        if self.local_head is not None:
            local = ((tiles.float() - pooled[:, None, None, :]) / self.local_std).clamp(-6, 6)
            detail = self.local_head(local).squeeze(-1)
            field = field + detail - detail.mean(dim=(1, 2), keepdim=True)
        return (MAX_LOG_RESIDUAL * torch.tanh(field / MAX_LOG_RESIDUAL)).expand(-1, *GRID)


def train_head(data, fit, base_scale, architecture, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pooled = data.pooled[fit]
    head = ResidualHead(
        architecture, pooled.mean(dim=0), pooled.std(dim=0, correction=0).clamp_min(1e-3),
        data.variances[fit].mean(dim=0).sqrt().clamp_min(1e-3),
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=LR / 20)
    fit_cpu = fit.cpu().numpy()
    history = []
    for _ in range(EPOCHS):
        order = torch.from_numpy(rng.permutation(fit_cpu)).to(DEVICE)
        total = torch.zeros((), device=DEVICE)
        for batch in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            tiles = None if architecture == "pooled" else data.features[batch]
            grid = head(tiles, data.pooled[batch])
            residual = sample_grid(grid, data.index[batch], data.weight[batch])
            prediction = data.sample_prediction[batch] * base_scale[batch, None].float()
            prediction = (prediction * residual.exp()).clamp(MIN_DEPTH_M, MAX_DEPTH_M)
            truth = data.sample_truth[batch]
            loss = ((prediction - truth).abs() / truth).mean() + RESIDUAL_PENALTY * residual.square().mean()
            loss.backward()
            optimizer.step()
            total = total + loss.detach() * len(batch)
        scheduler.step()
        value = (total / len(fit)).item()
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite {architecture} training loss")
        history.append(value)
    return head.eval(), history


@torch.no_grad()
def prediction_batches(data, positions, scale, head=None, strength=0.):
    for batch in positions.split(BATCH):
        corrected = data.prediction[batch].double() * scale[batch, None, None]
        if head is not None:
            tiles = None if head.architecture == "pooled" else data.features[batch]
            field = upsample(head(tiles, data.pooled[batch])).double()
            corrected = corrected * (strength * field).exp()
        assert torch.isfinite(corrected).all()
        yield batch, corrected, data.truth[batch]


def score_batch(prediction, truth):
    pred = prediction[:, EVAL_CROP[0], EVAL_CROP[1]].clamp(MIN_DEPTH_M, MAX_DEPTH_M)
    gt = truth[:, EVAL_CROP[0], EVAL_CROP[1]].double()
    valid = (gt > MIN_DEPTH_M) & (gt < MAX_DEPTH_M) & torch.isfinite(gt)
    samples = valid.sum(dim=(1, 2))
    assert (samples > 0).all()
    gt = torch.where(valid, gt, 1.)
    error = pred - gt
    absrel = ((error.abs() / gt) * valid).sum(dim=(1, 2)) / samples
    rmse = ((error.square() * valid).sum(dim=(1, 2)) / samples).sqrt()
    ratio = torch.maximum(pred / gt, gt / pred)
    delta1 = ((ratio < DELTA1_THRESHOLD) & valid).sum(dim=(1, 2)).double() / samples
    return torch.stack((absrel, rmse, delta1), dim=-1).cpu().numpy()


def score(data, positions, scale, head=None, strength=0., exact=False):
    batches = []
    max_difference = np.zeros(len(METRICS))
    for _, pred, gt in prediction_batches(data, positions, scale, head, strength):
        if exact:
            measurements = [evaluate_nyu_depth(p, g) for p, g in zip(pred.cpu().numpy(), gt.cpu().numpy())]
            batches.append(np.array([[row[key] for key in METRICS] for row in measurements]))
        else:
            scored = score_batch(pred, gt)
            direct = evaluate_nyu_depth(pred[0].cpu().numpy(), gt[0].cpu().numpy())
            difference = np.abs(scored[0] - [direct[metric] for metric in METRICS])
            max_difference = np.maximum(max_difference, difference)
            batches.append(scored)
    assert np.all(max_difference <= [1e-12, 1e-12, 0.]), max_difference
    return np.concatenate(batches, axis=0), max_difference


def count_parameters(head):
    return sum(weight.numel() for weight in head.parameters())


OPTIONS = tuple((architecture, strength) for architecture in ARCHITECTURES for strength in STRENGTHS)


def scales_for_camera(focal, record):
    intercept, slope = record["parameters"]
    return torch.from_numpy(np.exp(intercept + slope * (focal - record["mean_focal"]))).to(DEVICE)


def verify_fold(data, fit_indices, validation_indices, universe):
    fit, validation = set(fit_indices), set(validation_indices)
    assert len(fit) == len(fit_indices) and len(validation) == len(validation_indices)
    assert not fit & validation and fit | validation == universe
    assert not ({data.scenes[data.location[i]] for i in fit} & {
        data.scenes[data.location[i]] for i in validation
    })


def select_option(means, family):
    baseline, camera = means[:2]
    eligible = []
    for index, (architecture, strength) in enumerate(OPTIONS):
        is_spatial = architecture != "pooled"
        if is_spatial != (family == "spatial_residual"):
            continue
        result = means[index + 2]
        if np.all((result - baseline) * SCORE_SIGN > TOLERANCE) and result[0] < camera[0] - TOLERANCE:
            eligible.append(index)
    if not eligible:
        return None
    best = min(means[index + 2, 0] for index in eligible)
    tied = [index for index in eligible if means[index + 2, 0] <= best + TOLERANCE]
    return min(tied, key=lambda i: (ARCHITECTURES.index(OPTIONS[i][0]), OPTIONS[i][1]))


def persist_model(path, head, data, verify_positions):
    tensors = {key: tensor.detach().cpu().numpy() for key, tensor in head.state_dict().items()}
    np.savez(path, **tensors)
    clone = ResidualHead(head.architecture, head.pooled_mean, head.pooled_std, head.local_std).to(DEVICE).eval()
    with np.load(path, allow_pickle=False) as loaded:
        clone.load_state_dict({key: torch.from_numpy(loaded[key]) for key in loaded.files}, strict=True)
    with torch.no_grad():
        tiles = None if head.architecture == "pooled" else data.features[verify_positions]
        pooled = data.pooled[verify_positions]
        assert torch.equal(head(tiles, pooled), clone(tiles, pooled))


def fit_and_score(data, focal, outer_folds, inner_folds, prior_inner, old_rows, output):
    inner_values = np.full((5, 2 + len(OPTIONS), len(data.indices), 3), np.nan)
    outer_values = np.full((len(METHODS), len(data.indices), 3), np.nan)
    records = []
    model_directory = output / "fold_models"
    model_directory.mkdir()
    all_validated = set()
    max_error = np.zeros(3)
    fold_ids = np.full(len(data.indices), -1)

    for outer, nested in zip(outer_folds, inner_folds):
        number = outer["fold"]
        assert nested["outer_fold"] == number
        fit_indices = outer["fit_indices"]
        validation_indices = outer["validation_indices"]
        verify_fold(data, fit_indices, validation_indices, set(data.indices))
        assert len(fit_indices) == 636 and len(validation_indices) == 159
        assert not set(validation_indices) & all_validated
        all_validated.update(validation_indices)
        selection_record = {
            "fold": number, "fit_indices": fit_indices, "validation_indices": validation_indices,
            "inner_folds": [],
        }
        inner_covered = set()
        for inner in nested["inner_folds"]:
            inner_number = inner["inner_fold"]
            train_indices = inner["fit_indices"]
            heldout_indices = inner["validation_indices"]
            verify_fold(data, train_indices, heldout_indices, set(fit_indices))
            assert len(train_indices) == 424 and len(heldout_indices) == 212
            assert not inner_covered.intersection(heldout_indices)
            inner_covered.update(heldout_indices)
            train = data.positions(train_indices)
            holdout = data.positions(heldout_indices)
            holdout_cpu = holdout.cpu().numpy()
            camera_scale = scales_for_camera(focal, inner["camera_fit"])
            baseline_scale = inner["global_B_fit"]["scale"]
            assert np.allclose(camera_scale[holdout].cpu().numpy(),
                               prior_inner["scales"][number, 1, holdout_cpu], rtol=0, atol=1e-12)
            assert np.all(prior_inner["scales"][number, 0, holdout_cpu] == baseline_scale)
            inner_values[number, :2][:, holdout_cpu] = prior_inner["metrics"][number, :2][:, holdout_cpu]
            camera_values, error = score(data, holdout, camera_scale)
            assert np.allclose(camera_values, inner_values[number, 1, holdout_cpu], rtol=0, atol=1e-9)
            max_error = np.maximum(max_error, error)
            details = {"inner_fold": inner_number, "fit_indices": train_indices,
                       "validation_indices": heldout_indices, "models": {}}
            for arch_number, architecture in enumerate(ARCHITECTURES):
                seed = SEED + 100 * number + inner_number
                head, history = train_head(data, train, camera_scale, architecture, seed)
                details["models"][architecture] = {
                    "fit_loss_by_epoch": history, "seed": seed, "coefficients": count_parameters(head),
                }
                for strength_number, strength in enumerate(STRENGTHS):
                    option = 2 + arch_number * len(STRENGTHS) + strength_number
                    scores, error = score(data, holdout, camera_scale, head, strength)
                    inner_values[number, option, holdout_cpu] = scores
                    max_error = np.maximum(max_error, error)
            selection_record["inner_folds"].append(details)
            print(f"Outer fold {number + 1}, inner fold {inner_number + 1}: all six options scored.",
                  flush=True)
        assert inner_covered == set(fit_indices)
        train = data.positions(fit_indices)
        holdout = data.positions(validation_indices)
        holdout_cpu = holdout.cpu().numpy()
        means = inner_values[number][:, train.cpu().numpy()].mean(axis=1)
        assert np.isfinite(means).all()
        selection_record["inner_means"] = [
            {"method": name, "metrics": dict(zip(METRICS, result.tolist()))}
            for name, result in zip(
                ["global_B", "camera_scale", *[f"{arch}:{strength:g}" for arch, strength in OPTIONS]],
                means,
            )
        ]
        camera_scale = scales_for_camera(focal, outer["camera_reference"])
        for i, method in enumerate(METHODS[:3]):
            for index in validation_indices:
                assert int(old_rows[index, method]["fold"]) == number
            scales = torch.ones(len(data.indices), dtype=torch.float64, device=DEVICE)
            historical_scales = np.array([float(old_rows[index, method]["scale"]) for index in validation_indices])
            scales[holdout] = torch.from_numpy(historical_scales).to(DEVICE)
            if method == "global_B":
                assert np.all(historical_scales == outer["global_B_fit"]["scale"])
            if method == "camera_scale":
                assert np.allclose(historical_scales, camera_scale[holdout].cpu().numpy(), rtol=0, atol=1e-12)
            values, _ = score(data, holdout, scales, exact=True)
            old = np.array([[float(old_rows[index, method][k]) for k in METRICS] for index in validation_indices])
            assert np.allclose(values, old, rtol=0, atol=1e-12)
            outer_values[i, holdout_cpu] = values
        for i, family in enumerate(METHODS[3:], start=3):
            chosen = select_option(means, family)
            if chosen is None:
                outer_values[i, holdout_cpu] = outer_values[1, holdout_cpu]
                selection_record[family] = {"fallback": "camera_scale"}
            else:
                architecture, strength = OPTIONS[chosen]
                seed = SEED + 100 * number + 23
                head, history = train_head(data, train, camera_scale, architecture, seed)
                saved_path = model_directory / f"fold_{number + 1}_{family}.npz"
                persist_model(saved_path, head, data, holdout[:3])
                values, _ = score(data, holdout, camera_scale, head, strength, exact=True)
                outer_values[i, holdout_cpu] = values
                selection_record[family] = {
                    "architecture": architecture, "strength": strength,
                    "fit_loss_by_epoch": history, "seed": seed, "coefficients": count_parameters(head),
                    "weights": saved_path.relative_to(output).as_posix(),
                }
            print(f"Outer fold {number + 1}, {family}: {selection_record[family].get('architecture', 'camera_scale')}",
                  flush=True)
        selection_record["camera_reference"] = outer["camera_reference"]
        fold_ids[holdout_cpu] = number
        records.append(selection_record)
    assert len(all_validated) == len(data.indices) and (fold_ids >= 0).all()
    assert np.isfinite(outer_values).all()
    return outer_values, inner_values, records, fold_ids, max_error


def means(values):
    return {method: dict(zip(METRICS, row.tolist())) for method, row in zip(METHODS, values.mean(axis=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--feature-dir", type=Path, default=OUTPUT / "development_features")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "nested_cv")
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if not args.execute:
        print(f"Use --execute to create {output}")
        return
    require_runtime()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    feature_dir = ROOT / args.feature_dir
    prior = {
        name: checked_file(PRIOR_RUN, name) for name in (
            "features.npz", "inner_folds.json", "outer_folds.json", "inner_validation.npz", "per_image_metrics.csv",
        )
    }
    source_paths = [
        Path(__file__).resolve(), SPLIT_PATH, BASE / "development_baseline/per_image_metrics.csv",
        feature_dir / "completion.json", *prior.values(), SAMPLING_RUN / "completion.json",
        *[ROOT / "scripts" / filename for filename in (
            "extract_nyu_spatial_residual_independent.py", "nyu_metrics.py", "nyu_data.py",
            "run_nyu_camera_depth_independent.py", "run_nyu_scale_tradeoff.py", "run_nyu_calibration.py",
        )],
    ]
    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_paths}
    save_json(output / "protocol.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "Lightweight custom frozen-feature refinement, outside strict 5.3B",
        "scope": "795 official development images, 5 outer scene folds and 3 inner scene folds per outer fold",
        "framework": {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                      "deterministic_algorithms": True},
        "inputs": "One RGB-only forward of frozen UniDepthV2; no GT camera; historical development cache checked by hash",
        "camera_scale": "Fold-local two-parameter camera heads replayed from independent camera/depth experiments",
        "models": ["pooled linear", "pooled linear plus centered linear field",
                   "pooled linear plus centered 16-unit SiLU field"],
        "features": "322 fixed dense channels at 35x46, with fit-only global and local normalization",
        "correction": "D=s_camera * P * exp(strength * bilinear(0.25*tanh((global+centered local)/0.25)))",
        "strengths": STRENGTHS,
        "training": {"sampled_pixels_per_image": PIXELS, "pixel_source": "first 2048 of fixed uniform sample cache",
                     "loss": "equal-image clipped AbsRel plus squared sampled log residual",
                     "residual_penalty": RESIDUAL_PENALTY, "epoch_count": EPOCHS, "batch_images": BATCH,
                     "optimizer": "AdamW, cosine anneal to LR/20", "learning_rate": LR,
                     "weight_decay": WEIGHT_DECAY},
        "selection": "Separate pooled and spatial rows. Choose smallest inner OOF AbsRel among configurations "
                     "that improve all three metrics over 5.3B and improve AbsRel over the camera head by >1e-6. "
                     "Within AbsRel 1e-6 choose simpler architecture then smaller strength. "
                     "Use the camera head if no candidate qualifies.",
        "target": "At least 10% lower pooled outer OOF AbsRel than 5.3B and improvement on RMSE and delta1",
        "references": list(METHODS[:3]), "test_evaluation": False, "full_development_refit": False,
        "source_sha256": hashes,
    })
    data = Development(feature_dir)
    with np.load(prior["features.npz"], allow_pickle=False) as cached_focal:
        assert np.array_equal(cached_focal["indices"], data.indices)
        focal = cached_focal["focal"]
    with np.load(prior["inner_validation.npz"], allow_pickle=False) as cache:
        assert np.array_equal(cache["indices"], data.indices)
        prior_inner = {key: cache[key] for key in ("scales", "metrics")}
    with prior["per_image_metrics.csv"].open(encoding="utf-8", newline="") as stream:
        old_rows = {(int(row["python_index"]), row["method"]): row for row in csv.DictReader(stream)}
    outer_folds = read_json(prior["outer_folds.json"])
    inner_folds = read_json(prior["inner_folds.json"])
    values, inner_values, records, fold_ids, maximum = fit_and_score(
        data, focal, outer_folds, inner_folds, prior_inner, old_rows, output
    )
    save_json(output / "folds.json", records)
    np.savez_compressed(
        output / "inner_validation.npz", indices=data.indices, options=np.array(OPTIONS, dtype=str),
        metrics=inner_values, metric_names=METRICS,
    )
    rows = [
        {"python_index": int(index), "fold": int(fold_ids[position]), "scene": data.scenes[position],
         "method": method, **dict(zip(METRICS, values[j, position].tolist()))}
        for position, index in enumerate(data.indices) for j, method in enumerate(METHODS)
    ]
    assert len(rows) == len({(row["method"], row["python_index"]) for row in rows}) == 3975
    save_csv(output / "per_image_metrics.csv", rows)
    _, scenes = np.unique(data.scenes, return_inverse=True)
    comparisons = {
        method: {
            reference: compare(values[j], values[i], scenes)
            for i, reference in enumerate(METHODS) if i < j
        }
        for j, method in enumerate(METHODS) if j >= 3
    }
    summary = {
        "methods": means(values), "images": len(data.indices), "scenes": len(set(data.scenes)),
        "folds": [{"fold": f, "methods": means(values[:, fold_ids == f])} for f in range(5)],
        "comparisons": comparisons, "target_absrel": float(.9 * values[0, :, 0].mean()),
        "joint_target_met": {
            method: row["global_B"]["all_three_improve"] and row["global_B"]["absrel_relative_reduction"] >= .1
            for method, row in comparisons.items()
        },
        "test_evaluated": False, "full_development_model_fitted": False,
        "wall_seconds": time.perf_counter() - started,
        "peak_allocated_mib_training_and_scoring": torch.cuda.max_memory_allocated() / 2**20,
    }
    assert all(sha256_file(ROOT / path) == digest for path, digest in hashes.items())
    save_json(output / "summary.json", summary)
    save_json(output / "verification.json", {
        "official_indices_and_scene_isolation_checked": True,
        "development_sources_and_artifact_hashes_checked": True,
        "historical_references_reproduced_per_image": len(data.indices) * 3,
        "inner_metrics_max_difference_vs_course_evaluator": dict(zip(METRICS, maximum.tolist())),
        "interpolation_training_sample_max_difference": data.interpolation_max_difference,
        "saved_fold_models_replayed_exactly_on_three_images_each": True,
        "complete_outer_metric_rows": len(rows), "test_rgb_gt_or_predictions_read": False,
    })
    save_json(output / "completion.json", {
        "status": "complete", "artifacts_sha256": {
            file.relative_to(output).as_posix(): sha256_file(file) for file in output.rglob("*") if file.is_file()
        },
    })
    for method, metrics in summary["methods"].items():
        print(method, metrics, flush=True)


if __name__ == "__main__":
    main()
