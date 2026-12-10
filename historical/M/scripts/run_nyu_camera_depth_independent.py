"""Compare camera and depth statistics on the NYU development split."""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.optimize import minimize

from nyu_calibration import fit_scale, prepare_fit_data
from nyu_data import DATA_PATH, ROOT, SPLIT_PATH, load_nyu_splits
from nyu_metrics import DELTA1_THRESHOLD, EVAL_CROP, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth
from run_nyu_calibration import make_folds, read_strings, sha256_file
from run_nyu_scale_tradeoff import BASE, read_pair, read_rows, save_csv, save_json
from inspect_unidepth_sample import read_json


CAMERA_RUN = BASE / "camera_scale_independent_20261115"
SAMPLING_RUN = BASE / "power_global_independent_20261115_cv"
OUTPUT = BASE / "camera_depth_independent_20261115_nested"
METRICS = ("abs_rel", "rmse_m", "delta1")
METHODS = ("global_B", "camera_scale", "depth_statistics", "camera_depth_statistics")
DIRECTION = np.array([-1, -1, 1])
TOLERANCE = 1e-6
RANDOM_SEED = 20261115
LOG_SCALE_BOUNDS = (float(np.log(.5)), float(np.log(1.5)))
FEATURE_NAMES = (
    "log_median", "log_median_minus_q10", "log_q90_minus_median",
    "lower_middle_minus_global_median", "upper_middle_minus_lower_middle",
)


@dataclass(frozen=True)
class Candidate:
    statistics: int
    camera: bool
    interactions: bool
    penalty: float

    @property
    def coefficients(self):
        return 1 + self.camera + self.statistics * (1 + self.interactions)


DEPTH_CANDIDATES = tuple(
    Candidate(count, False, False, penalty)
    for count in (3, 5) for penalty in (0., .3, 3.)
)
COMBINED_CANDIDATES = tuple(
    Candidate(count, True, interactions, penalty)
    for count in (3, 5) for interactions in (False, True) for penalty in (0., .3, 3.)
)
CANDIDATES = DEPTH_CANDIDATES + COMBINED_CANDIDATES


def depth_statistics(prediction):
    """Compute fixed image statistics from the uncorrected depth, without a GT mask."""
    log_depth = np.log(prediction[2::4, 2::4].astype(np.float64))
    near, median, far = np.quantile(log_depth, [.1, .5, .9])
    lower = float(np.median(log_depth[84:112, 40:120]))
    upper = float(np.median(log_depth[12:40, 40:120]))
    return np.array([median, median - near, far - median, lower - median, upper - lower])


def valid_pixels(prediction, truth):
    gt = truth[EVAL_CROP].astype(np.float64)
    valid = np.isfinite(gt) & (gt > MIN_DEPTH_M) & (gt < MAX_DEPTH_M)
    return prediction[EVAL_CROP].astype(np.float64)[valid], gt[valid]


class SampledAbsRel:
    """Store the hinge breakpoints of each image's clipped AbsRel as a function of scale."""

    def __init__(self, prediction, truth):
        slopes = prediction / truth / prediction.shape[1]
        events = np.concatenate(
            [MIN_DEPTH_M / prediction, truth / prediction, MAX_DEPTH_M / prediction], axis=1
        )
        changes = np.concatenate([-slopes, 2 * slopes, -slopes], axis=1)
        order = np.argsort(events, axis=1, kind="stable")
        self.events = np.take_along_axis(events, order, axis=1)
        changes = np.take_along_axis(changes, order, axis=1)
        pad = ((0, 0), (1, 0))
        self.slopes = np.pad(np.cumsum(changes, axis=1), pad)
        self.offsets = np.pad(np.cumsum(-changes * self.events, axis=1), pad)
        self.constant = np.mean(1 - MIN_DEPTH_M / truth, axis=1)

    def values_and_log_gradients(self, rows, scales):
        # One vectorized upper-bound search per batch, one scale per image.
        width = self.events.shape[1]
        left = np.zeros(len(rows), dtype=np.intp)
        right = np.full(len(rows), width, dtype=np.intp)
        for _ in range(width.bit_length()):
            middle = (left + right) // 2
            move_right = (middle < width) & (
                self.events[rows, np.minimum(middle, width - 1)] <= scales
            )
            left = np.where(move_right, middle + 1, left)
            right = np.where(move_right, right, middle)
        log_gradient = self.slopes[rows, left] * scales
        values = self.constant[rows] + log_gradient + self.offsets[rows, left]
        return values, log_gradient


def full_pixel_metrics(prediction, truth, fit_stats, scales):
    """Score many scales on all valid pixels, using sorted prefix sums."""
    pred, gt = valid_pixels(prediction, truth)
    count = len(gt)
    prefix = lambda values: np.r_[0., np.cumsum(values, dtype=np.float64)]
    absrel_prefix = np.r_[0., fit_stats.absrel_prefix]
    crossing = np.searchsorted(fit_stats.ratios, scales, side="right")
    abs_error = scales * (2 * absrel_prefix[crossing] - absrel_prefix[-1]) + count - 2 * crossing

    order = pred.argsort(kind="stable")
    pred, gt = pred[order], gt[order]
    lo = np.searchsorted(pred, MIN_DEPTH_M / scales, side="left")
    hi = np.searchsorted(pred, MAX_DEPTH_M / scales, side="right")
    inv_gt, ratio = prefix(1 / gt), prefix(pred / gt)
    abs_error -= MIN_DEPTH_M * inv_gt[lo] - scales * ratio[lo]
    abs_error -= scales * (ratio[-1] - ratio[hi]) - MAX_DEPTH_M * (inv_gt[-1] - inv_gt[hi])

    pred_sq, pred_gt, gt_sum = prefix(pred * pred), prefix(pred * gt), prefix(gt)
    squared_error = (
        gt @ gt + scales**2 * (pred_sq[hi] - pred_sq[lo])
        - 2 * scales * (pred_gt[hi] - pred_gt[lo])
        + lo * MIN_DEPTH_M**2 - 2 * MIN_DEPTH_M * gt_sum[lo]
        + (count - hi) * MAX_DEPTH_M**2 - 2 * MAX_DEPTH_M * (gt_sum[-1] - gt_sum[hi])
    )
    threshold = DELTA1_THRESHOLD
    lower_failure = np.sort((gt / (threshold * pred))[gt / MIN_DEPTH_M >= threshold])
    upper_failure = np.sort((threshold * gt / pred)[MAX_DEPTH_M / gt >= threshold])
    lower_count = len(lower_failure) - np.searchsorted(lower_failure, scales, side="left")
    upper_count = np.searchsorted(upper_failure, scales, side="right")
    delta1 = (count - lower_count - upper_count) / count
    # A threshold tie can round differently in division and multiplication.
    # In that case use the course evaluator for that scale.
    lower = scales * (1 - 1e-13)
    upper = scales * (1 + 1e-13)
    near_tie = np.zeros(len(scales), dtype=bool)
    for limits in (lower_failure, upper_failure):
        near_tie |= np.searchsorted(limits, lower) != np.searchsorted(limits, upper, side="right")
    for i in np.flatnonzero(near_tie):
        measured = evaluate_nyu_depth(prediction.astype(np.float64) * scales[i], truth)
        delta1[i] = measured["delta1"]
    return np.column_stack((abs_error / count, np.sqrt(np.maximum(squared_error, 0) / count), delta1))


def inner_scene_folds(outer_fit, scene_names, seed):
    """Assign whole scenes to three folds, balancing the number of images."""
    by_scene = {}
    for row in outer_fit:
        by_scene.setdefault(scene_names[row], []).append(row)
    names = np.random.default_rng(seed).permutation(sorted(by_scene)).tolist()
    names.sort(key=lambda name: -len(by_scene[name]))
    buckets = [[] for _ in range(3)]
    for name in names:
        smallest = min(buckets, key=len)
        smallest.extend(by_scene[name])
    for validation in buckets:
        fit = np.setdiff1d(outer_fit, validation)
        validation = np.sort(validation)
        assert not ({scene_names[i] for i in fit} & {scene_names[i] for i in validation})
        yield fit, validation


def fit_normalization(features, fit):
    mean = features[fit].mean(axis=0)
    std = features[fit].std(axis=0)
    return mean, np.where(std < 1e-12, 1, std)


def design_matrix(focal, statistics, fit, candidate):
    """Construct columns using only fitting images to estimate normalization."""
    mean_focal = float(focal[fit].mean())
    centered_focal = focal - mean_focal
    stats = statistics[:, :candidate.statistics]
    mean, std = fit_normalization(stats, fit)
    depth_columns = np.clip((stats - mean) / std, -4, 4)
    columns = [np.ones((len(focal), 1))]
    state = {"statistics_mean": mean.tolist(), "statistics_std": std.tolist()}
    if candidate.camera:
        columns.append(centered_focal[:, None])
        state["mean_focal"] = mean_focal
    columns.append(depth_columns)
    if candidate.interactions:
        focal_std = max(1e-12, float(centered_focal[fit].std()))
        focal_standardized = np.clip(centered_focal / focal_std, -4, 4)
        interactions = focal_standardized[:, None] * depth_columns
        mean, std = fit_normalization(interactions, fit)
        columns.append(np.clip((interactions - mean) / std, -4, 4))
        state.update(focal_std=focal_std, interaction_mean=mean.tolist(), interaction_std=std.tolist())
    return np.column_stack(columns), state


def fit_head(loss, fit, design, starts, bounds, penalty, clip_scales):
    """Minimize sampled clipped AbsRel plus L2 on added standardized terms."""
    fit_design = design[fit]

    def objective(parameters):
        log_scale = fit_design @ parameters
        active = np.ones(len(fit))
        if clip_scales:
            low, high = LOG_SCALE_BOUNDS
            active = (low < log_scale) & (log_scale < high)
            log_scale = np.clip(log_scale, low, high)
        value, gradient = loss.values_and_log_gradients(fit, np.exp(log_scale))
        return (
            value.mean() + .5 * np.dot(penalty, parameters**2),
            fit_design.T @ (gradient * active) / len(fit) + penalty * parameters,
        )

    runs = []
    for start in starts:
        fit_result = minimize(
            objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 150, "maxls": 40, "ftol": 1e-12, "gtol": 1e-8},
        )
        runs.append(fit_result)
    converged = [result for result in runs if result.success and np.isfinite(result.fun)]
    best = min(converged, key=lambda result: result.fun) if converged else None
    minimum = min(result.fun for result in runs)
    if best is None or best.fun > minimum + 1e-8:
        # The objective has kinks. Retry with a bounded derivative-free line search.
        retry = minimize(
            lambda parameters: objective(parameters)[0],
            min(runs, key=lambda result: result.fun).x, method="Powell",
            bounds=bounds, options={"maxiter": 150, "xtol": 1e-8, "ftol": 1e-10},
        )
        runs.append(retry)
        if retry.success and (best is None or retry.fun < best.fun):
            best = retry
    if best is None or best.fun > min(objective(start)[0] for start in starts) + 1e-9:
        raise RuntimeError(f"Scale head optimization failed: {[str(run.message) for run in runs]}")
    return best.x, {
        "parameters": best.x.tolist(), "loss": float(best.fun),
        "attempts": [
            {"loss": float(run.fun), "success": bool(run.success), "message": str(run.message)}
            for run in runs
        ],
    }


def camera_head(loss, focal, fit, baseline_scale):
    center = float(focal[fit].mean())
    design = np.column_stack((np.ones(len(focal)), focal - center))
    starts = [np.array([np.log(baseline_scale), slope]) for slope in (-1., 0., 1.)]
    params, result = fit_head(
        loss, fit, design, starts, [LOG_SCALE_BOUNDS, (-2., 2.)], np.zeros(2), False
    )
    result["mean_focal"] = center
    return np.exp(design @ params), params, result


def candidate_head(loss, focal, statistics, fit, candidate, baseline_scale, camera_params):
    design, normalization = design_matrix(focal, statistics, fit, candidate)
    shared = 2 if candidate.camera else 1
    if candidate.camera:
        start = np.r_[camera_params, np.zeros(candidate.coefficients - shared)]
        bounds = [LOG_SCALE_BOUNDS, (-2., 2.)]
    else:
        start = np.r_[np.log(baseline_scale), np.zeros(candidate.coefficients - shared)]
        bounds = [LOG_SCALE_BOUNDS]
    extra = candidate.coefficients - shared
    bounds += [(-.25, .25)] * extra
    penalty = np.r_[np.zeros(shared), np.full(extra, candidate.penalty)]
    params, fit_record = fit_head(loss, fit, design, [start], bounds, penalty, True)
    fit_record.update(normalization=normalization, candidate=asdict(candidate))
    return np.exp(np.clip(design @ params, *LOG_SCALE_BOUNDS)), fit_record


def checked_file(run, filename):
    path = run / filename
    record = read_json(run / "completion.json")
    if record["status"] != "complete" or sha256_file(path) != record["artifacts_sha256"][filename]:
        raise ValueError(f"Historical artifact verification failed for {path}")
    return path


def load_inputs():
    rows = read_rows("development")
    indices = np.asarray([int(row["python_index"]) for row in rows])
    assert np.array_equal(indices, load_nyu_splits()["development"])
    with np.load(checked_file(CAMERA_RUN, "camera_features.npz"), allow_pickle=False) as camera:
        assert np.array_equal(indices, camera["indices"])
        focal = camera["log_normalized_focal"]
        intrinsics = camera["intrinsics"]
        derived = .5 * (
            np.log(intrinsics[:, 0, 0] / 640) + np.log(intrinsics[:, 1, 1] / 480)
        )
        # Vector log under Windows can round a few values differently from the WSL scalar log.
        assert np.allclose(derived, focal, rtol=0, atol=1e-15) and np.isfinite(focal).all()
    with np.load(checked_file(SAMPLING_RUN, "training_samples.npz"), allow_pickle=False) as sample:
        assert np.array_equal(indices, sample["indices"])
        assert sample["gt"].shape == (795, 4096)
        return (
            rows, indices, focal, sample["crop_flat_positions"],
            3 * np.exp(sample["log_prediction_over_3"]), sample["gt"],
        )


def check_sampled_loss(loss, prediction, truth):
    rows = np.array([0, 1, 395, 793, 794])
    scales = np.array([.005, .91, 1., 1.4, 100.])
    value, gradient = loss.values_and_log_gradients(rows, scales)
    raw = prediction[rows] * scales[:, None]
    clipped = np.clip(raw, MIN_DEPTH_M, MAX_DEPTH_M)
    gt = truth[rows]
    expected = np.mean(np.abs(clipped - gt) / gt, axis=1)
    expected_gradient = np.mean(
        np.sign(clipped - gt) * raw / gt * ((raw > MIN_DEPTH_M) & (raw < MAX_DEPTH_M)), axis=1
    )
    assert np.allclose(value, expected, rtol=0, atol=1e-10)
    assert np.allclose(gradient, expected_gradient, rtol=0, atol=1e-10)


def select_candidate(scores, candidates):
    reference = scores[0]
    eligible = [
        i for i in candidates
        if np.all((scores[i + 2] - reference) * DIRECTION > TOLERANCE)
    ]
    if not eligible:
        return None
    minimum = min(scores[i + 2, 0] for i in eligible)
    tied = [i for i in eligible if scores[i + 2, 0] <= minimum + TOLERANCE]
    return min(tied, key=lambda i: (CANDIDATES[i].coefficients, -CANDIDATES[i].penalty, i))


def compare(candidate, reference, scenes):
    diff = candidate - reference
    scene_counts = np.bincount(scenes)
    scene_sums = np.column_stack([np.bincount(scenes, weights=column) for column in diff.T])
    sampled = np.random.default_rng(RANDOM_SEED).integers(
        0, len(scene_counts), (10000, len(scene_counts))
    )
    replicates = scene_sums[sampled].sum(axis=1) / scene_counts[sampled].sum(axis=1)[:, None]
    intervals = np.quantile(replicates, [.025, .975], axis=0).T
    difference = diff.mean(axis=0)
    absolute_delta = diff[:, 0]
    return {
        "mean_difference": dict(zip(METRICS, difference.tolist())),
        "absrel_relative_reduction": float(-difference[0] / reference[:, 0].mean()),
        "all_three_improve": bool(np.all(difference * DIRECTION > TOLERANCE)),
        "scene_bootstrap_95pct": dict(zip(METRICS, intervals.tolist())),
        "absrel_improved_worse_tied": [
            int((absolute_delta < -TOLERANCE).sum()), int((absolute_delta > TOLERANCE).sum()),
            int((np.abs(absolute_delta) <= TOLERANCE).sum()),
        ],
    }


def read_development_data(rows, indices, sampled_positions, sampled_prediction, sampled_truth):
    statistics = []
    fit_stats = []
    with h5py.File(DATA_PATH, "r") as data:
        scenes = read_strings(data, "scenes")
        folds = make_folds(indices.tolist(), scenes)
        for position, row in enumerate(rows):
            pred, gt = read_pair(data, "development", row)
            statistics.append(depth_statistics(pred))
            fit_stats.append(prepare_fit_data(pred, gt))
            positions = sampled_positions[position]
            assert len(np.unique(positions)) == 4096
            assert np.allclose(
                pred[EVAL_CROP].ravel()[positions], sampled_prediction[position], rtol=1e-14, atol=0
            )
            assert np.array_equal(gt[EVAL_CROP].ravel()[positions], sampled_truth[position])
            if (position + 1) % 200 == 0:
                print(f"Verified original depth, labels and fit samples for {position + 1}/795 images", flush=True)
    return np.stack(statistics), fit_stats, folds, [scenes[i] for i in indices]


def fit_inner_models(indices, folds, scene_names, focal, statistics, fit_stats, loss):
    positions = {index: position for position, index in enumerate(indices)}
    shape = (len(folds), len(CANDIDATES) + 2, len(indices))
    scales = np.full(shape, np.nan)
    records = []
    for fold in folds:
        number = fold["fold"]
        outer_fit = np.array([positions[i] for i in fold["fit_indices"]])
        inner_records = []
        for inner, (fit, validation) in enumerate(
            inner_scene_folds(outer_fit, scene_names, RANDOM_SEED + number)
        ):
            train = fit_scale([fit_stats[i] for i in fit], "absrel_unclipped")
            baseline_scale = train["scale"]
            camera_scale, camera_params, camera_record = camera_head(loss, focal, fit, baseline_scale)
            scales[number, 0, validation] = baseline_scale
            scales[number, 1, validation] = camera_scale[validation]
            models = []
            for j, candidate in enumerate(CANDIDATES):
                scale, record = candidate_head(
                    loss, focal, statistics, fit, candidate, baseline_scale, camera_params
                )
                scales[number, j + 2, validation] = scale[validation]
                models.append(record)
            inner_records.append({
                "inner_fold": inner, "fit_indices": indices[fit].tolist(),
                "validation_indices": indices[validation].tolist(), "global_B_fit": train,
                "camera_fit": camera_record, "candidate_models": models,
            })
            print(f"Fit outer fold {number + 1}, inner fold {inner + 1}", flush=True)
        assigned = np.isfinite(scales[number])
        assert assigned.sum() == len(outer_fit) * (len(CANDIDATES) + 2)
        assert assigned[:, outer_fit].all()
        records.append({"outer_fold": number, "inner_folds": inner_records})
    return scales, records


def score_inner_folds(rows, fit_stats, scales):
    metrics = np.full(scales.shape + (len(METRICS),), np.nan)
    max_error = np.zeros(len(METRICS))
    with h5py.File(DATA_PATH, "r") as data:
        for position, row in enumerate(rows):
            pred, gt = read_pair(data, "development", row)
            all_scales = scales[:, :, position]
            mask = np.isfinite(all_scales)
            used, inverse = np.unique(all_scales[mask], return_inverse=True)
            if position == 0:
                used = np.r_[used, .0005, .01, 1.25, 100.]
            measured = full_pixel_metrics(pred, gt, fit_stats[position], used)
            metrics[:, :, position][mask] = measured[inverse]
            if position == 0:
                checked = range(len(used))
            else:
                checked = (0, len(used) // 2, len(used) - 1)
            for j in checked:
                direct = evaluate_nyu_depth(pred.astype(np.float64) * used[j], gt)
                exact = np.array([direct[k] for k in METRICS])
                max_error = np.maximum(max_error, np.abs(exact - measured[j]))
            if (position + 1) % 200 == 0:
                print(f"Scored inner candidates on all valid pixels for {position + 1}/795 images", flush=True)
    assert np.all(max_error <= [1e-9, 1e-8, 0]), max_error
    return metrics, dict(zip(METRICS, max_error.tolist()))


def refit_outer_models(indices, folds, focal, statistics, fit_stats, loss, inner_metrics):
    old_folds = read_json(checked_file(CAMERA_RUN, "folds.json"))
    positions = {index: position for position, index in enumerate(indices)}
    scales = np.full((len(METHODS), len(indices)), np.nan)
    fold_ids = np.full(len(indices), -1)
    depth_ids = range(len(DEPTH_CANDIDATES))
    combined_ids = range(len(DEPTH_CANDIDATES), len(CANDIDATES))
    for fold, old in zip(folds, old_folds):
        number = fold["fold"]
        assert fold["fit_indices"] == old["fit_indices"] and fold["validation_indices"] == old["validation_indices"]
        fit = np.array([positions[i] for i in fold["fit_indices"]])
        validation = np.array([positions[i] for i in fold["validation_indices"]])
        scores = inner_metrics[number][:, fit].mean(axis=1)
        choices = (select_candidate(scores, depth_ids), select_candidate(scores, combined_ids))
        baseline = fit_scale([fit_stats[i] for i in fit], "absrel_unclipped")
        baseline_scale = baseline["scale"]
        assert baseline_scale == old["global_B_scale"]
        camera_params = np.asarray(old["fit"]["parameters"])
        center = float(focal[fit].mean())
        assert center == old["center"]
        camera_scale = np.exp(camera_params[0] + camera_params[1] * (focal - center))
        assert (fold_ids[validation] == -1).all()
        fold_ids[validation] = number
        scales[0, validation] = baseline_scale
        scales[1, validation] = camera_scale[validation]
        fold.update(
            global_B_fit=baseline,
            camera_reference={"parameters": camera_params.tolist(), "mean_focal": center},
            inner_means=[
                {"name": name, "mean": dict(zip(METRICS, row.tolist())),
                 "all_three_improve_vs_B": bool(np.all((row - scores[0]) * DIRECTION > TOLERANCE))}
                for name, row in zip(["global_B", "camera_scale", *range(len(CANDIDATES))], scores)
            ],
        )
        for method_index, chosen in enumerate(choices, start=2):
            method = METHODS[method_index]
            if chosen is None:
                # Retain the corresponding lower-complexity reference when no model qualifies.
                reference = 0 if method_index == 2 else 1
                scales[method_index, validation] = scales[reference, validation]
                fold[method] = {"selected_id": None, "fallback": METHODS[reference]}
            else:
                scale, model = candidate_head(
                    loss, focal, statistics, fit, CANDIDATES[chosen], baseline_scale, camera_params
                )
                scales[method_index, validation] = scale[validation]
                fold[method] = {"selected_id": chosen, "fit": model}
            print(f"Outer fold {number + 1}, {method}: {fold[method]['selected_id']}", flush=True)
    assert (fold_ids >= 0).all() and np.isfinite(scales).all()
    return scales, fold_ids


def score_outer_folds(rows, scales, fold_ids, scene_names):
    history = {}
    with checked_file(CAMERA_RUN, "per_image_metrics.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            history[(int(row["python_index"]), row["method"])] = row
    values = np.empty(scales.shape + (len(METRICS),))
    records = []
    with h5py.File(DATA_PATH, "r") as data:
        for position, row in enumerate(rows):
            prediction, truth = read_pair(data, "development", row)
            prediction = prediction.astype(np.float64)
            index = int(row["python_index"])
            for j, method in enumerate(METHODS):
                scale = float(scales[j, position])
                measurement = evaluate_nyu_depth(prediction * scale, truth)
                if j < 2:
                    old = history[index, method]
                    assert fold_ids[position] == int(old["fold"])
                    assert abs(scale - float(old["scale"])) < 1e-12
                    assert all(abs(measurement[k] - float(old[k])) < 1e-12 for k in METRICS)
                values[j, position] = [measurement[k] for k in METRICS]
                records.append({
                    "python_index": index, "scene": scene_names[position],
                    "fold": int(fold_ids[position]), "method": method, "scale": scale, **measurement,
                })
            if (position + 1) % 200 == 0:
                print(f"Scored outer holdouts for {position + 1}/795 images", flush=True)
    assert len(records) == len({(r["python_index"], r["method"]) for r in records}) == 3180
    return values, records


def score_table(values):
    return {
        method: dict(zip(METRICS, row.tolist()))
        for method, row in zip(METHODS, values.mean(axis=1))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if not args.execute:
        print(f"Use --execute to create {output}")
        return
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sources = [
        Path(__file__).resolve(), SPLIT_PATH, BASE / "development_baseline/per_image_metrics.csv",
        *[checked_file(CAMERA_RUN, name) for name in ("camera_features.npz", "folds.json", "per_image_metrics.csv")],
        checked_file(SAMPLING_RUN, "training_samples.npz"),
        *[ROOT / "scripts" / name for name in (
            "nyu_calibration.py", "nyu_data.py", "nyu_metrics.py", "run_nyu_calibration.py",
            "run_nyu_scale_tradeoff.py", "inspect_unidepth_sample.py",
        )],
    ]
    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources}
    save_json(output / "protocol.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "Custom lightweight per-image scale, outside strict 5.3B",
        "scope": "795 official development images only, 249 scenes, nested grouped 5 by 3 CV",
        "prediction_inputs": "Cached RGB-only frozen UniDepthV2 depth and predicted intrinsics",
        "camera_feature": "log geometric mean of the focal lengths normalized by width and height",
        "depth_statistics": FEATURE_NAMES,
        "depth_grid": "Depth[2::4,2::4]; upper[12:40,40:120] and lower[84:112,40:120] on this grid",
        "standardization": "Fit-only moments, all standardized depth columns and interaction columns capped at +/-4",
        "scale": "exp(intercept + linear terms); candidate application capped to [0.5,1.5]",
        "candidates": [asdict(candidate) for candidate in CANDIDATES],
        "fit": "Clipped image-equal AbsRel on same 4096 uniformly sampled GT-valid pixels/image as camera baseline; L2 on added standardized coefficients. Inner and outer scoring use all valid pixels.",
        "inner_folds": "Seed 20261115+outer_fold; whole scenes greedily balanced by image count",
        "selection": "Within each family, require all 3 inner OOF metrics improve over inner B by >1e-6; choose smallest AbsRel. Within 1e-6 prefer fewer coefficients then higher penalty; fallback to B for depth-only or camera for combined.",
        "target": "At least 10% lower pooled outer OOF AbsRel than 5.3B, with better RMSE and delta1",
        "limits": "No read of test image/GT/prediction content; no final fitting or deployment",
        "source_sha256": hashes,
    })
    rows, indices, focal, sample_pos, sample_pred, sample_gt = load_inputs()
    loss = SampledAbsRel(sample_pred, sample_gt)
    check_sampled_loss(loss, sample_pred, sample_gt)
    statistics, fit_stats, folds, scene_names = read_development_data(
        rows, indices, sample_pos, sample_pred, sample_gt
    )
    del sample_pos, sample_pred, sample_gt
    np.savez_compressed(output / "features.npz", indices=indices, focal=focal, depth_statistics=statistics)
    inner_scales, inner_folds = fit_inner_models(indices, folds, scene_names, focal, statistics, fit_stats, loss)
    save_json(output / "inner_folds.json", inner_folds)
    inner_metrics, max_error = score_inner_folds(rows, fit_stats, inner_scales)
    np.savez_compressed(
        output / "inner_validation.npz", indices=indices, scales=inner_scales, metrics=inner_metrics,
        metric_names=METRICS,
    )
    scales, fold_ids = refit_outer_models(indices, folds, focal, statistics, fit_stats, loss, inner_metrics)
    del fit_stats, loss
    save_json(output / "outer_folds.json", folds)
    values, records = score_outer_folds(rows, scales, fold_ids, scene_names)
    save_csv(output / "per_image_metrics.csv", records)
    _, scene_ids = np.unique(scene_names, return_inverse=True)
    versus_b = compare(values[3], values[0], scene_ids)
    comparisons = {
        "camera_depth_vs_B": versus_b,
        "camera_depth_vs_camera": compare(values[3], values[1], scene_ids),
        "camera_depth_vs_depth_only": compare(values[3], values[2], scene_ids),
    }
    summary = {
        "images": len(rows), "scenes": len(np.unique(scene_ids)),
        "methods": score_table(values), "comparisons": comparisons,
        "folds": [{"fold": f, "methods": score_table(values[:, fold_ids == f])} for f in range(5)],
        "target_absrel": float(.9 * values[0, :, 0].mean()),
        "joint_target_met": versus_b["all_three_improve"] and versus_b["absrel_relative_reduction"] >= .1,
        "test_evaluated": False, "full_development_model_fitted": False,
        "wall_seconds": time.perf_counter() - started,
    }
    assert all(sha256_file(ROOT / p) == digest for p, digest in hashes.items())
    save_json(output / "summary.json", summary)
    save_json(output / "verification.json", {
        "sampled_absrel_values_and_gradients_checked_against_pixels": True,
        "inner_metrics_maximum_error_vs_course_evaluator": max_error,
        "both_historical_references_reproduced_per_image": True,
        "fits_validation_and_historical_folds_checked": True,
        "immutable_input_hashes_checked": True, "outer_metric_rows_verified": len(records),
        "test_rgb_gt_or_predictions_read": False,
    })
    save_json(output / "completion.json", {
        "status": "complete",
        "artifacts_sha256": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()},
    })
    for method, means in summary["methods"].items():
        print(method, means)
    print("Combined model compared to 5.3B:", versus_b, flush=True)


if __name__ == "__main__":
    main()
