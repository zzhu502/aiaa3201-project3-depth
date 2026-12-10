"""Paired NYU development ablations with a scene-nested correction gate."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np

import run_nyu_spatial_residual_independent as spatial
from evaluate_nyu_calibration import region_masks
from freeze_nyu_spatial_residual_independent import COURSE, COURSE_SHA256, FINAL
from nyu_metrics import EVAL_CROP, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth
from run_nyu_scale_tradeoff import save_csv, save_json

torch = spatial.torch
DEVICE = spatial.DEVICE
METRICS = spatial.METRICS
ROOT = spatial.ROOT
ADJUSTMENT = spatial.OUTPUT / "adjustment_20261116"
FEATURES = spatial.OUTPUT / "development_features"
SEED_OFFSETS = (23, 29)
GATE_ACTIONS = ("global_B", "camera", "camera_mlp_050", "camera_mlp_075", "camera_mlp_100")
GATE_INPUTS = ("log_camera_over_B", "mean_log_depth", "mean_log_confidence", "field_mean", "field_std")
CANDIDATES = (
    "camera_mlp_050", "camera_mlp_075", "nested_gate", "B_mlp_100", "camera_linear_100",
    "camera_mlp_resampled", "camera_mlp_guided",
)
METHODS = ("global_B", "camera", "camera_mlp_100", *CANDIDATES,
           "camera_mlp_seed2", "B_mlp_seed2", "camera_linear_seed2")
PAIRED_CONTROL = {"B_mlp_100": "B_mlp_seed2", "camera_linear_100": "camera_linear_seed2"}
CROP = (slice(None), *EVAL_CROP)
PRACTICAL_LOSS = np.array([0.0005, 0.002, 0.001])
MIN_TAIL_GAIN = 0.002
MIN_RELATIVE_GAIN = 0.10
RIDGE = 0.05
SWITCH_MARGIN = 0.001
TAIL_COST = 0.75
TAIL_START = 0.01
GUIDE_SIGMA = 0.15


def utc():
    return datetime.now(timezone.utc).isoformat()


def constant_scale(data, fit_record):
    return torch.full((len(data.indices),), fit_record["scale"], dtype=torch.float64, device=DEVICE)


def fixed_plan(output):
    prior = {name: spatial.checked_file(spatial.PRIOR_RUN, name)
             for name in ("features.npz", "inner_folds.json", "outer_folds.json")}
    assert spatial.sha256_file(COURSE) == COURSE_SHA256
    assert spatial.read_json(FINAL / "completion.json")["status"] == "frozen"
    sources = [COURSE, spatial.SPLIT_PATH, Path(__file__).resolve(), Path(spatial.__file__),
               Path(sys.modules["nyu_metrics"].__file__), FEATURES / "completion.json",
               FINAL / "completion.json", FINAL / "development_per_image.csv",
               spatial.OUTPUT / "review_diagnostics/three_level_review.json", *prior.values()]
    save_json(output / "protocol.json", {
        "recorded_utc": utc(), "scope": "795 official NYU development images only",
        "classification": "Custom lightweight Part 3; global B is the strict scalar reference",
        "source_sha256": {str(path.relative_to(ROOT)): spatial.sha256_file(path) for path in sources},
        "selection": {
            "minimum_relative_AbsRel_gain_vs_B": MIN_RELATIVE_GAIN,
            "require_all_three_means_better_than_B": True,
            "max_mean_loss_vs_current_in_metric_order": PRACTICAL_LOSS.tolist(),
            "tail_definition": "Mean of the largest ceil(795*0.10) per-image AbsRel increases versus camera",
            "minimum_tail_reduction_vs_current": MIN_TAIL_GAIN,
            "paired_second_seed_checks": "Same mean margins and secondary-vs-B checks for B-MLP and linear",
            "ranking": "Among eligible candidates, lowest image-average AbsRel",
            "fallback": "Retain the original frozen result. Eligible candidates remain development evidence."
        },
        "ablation_methods": METHODS, "seed_offsets": SEED_OFFSETS,
        "gate": {"actions_in_tie_order": GATE_ACTIONS, "features": GATE_INPUTS, "ridge": RIDGE,
                 "inner_cost": "AbsRel + 0.75*max(AbsRel-AbsRel_camera-0.01,0)",
                 "switch_margin": SWITCH_MARGIN, "outer_input": "RGB-derived only",
                 "fit": "Three inner OOF predictions from each outer-fit scene subset; fit standardized ridge on cost differences versus full MLP; retain full unless predicted saving exceeds margin"},
        "resampling": "2048 uniform valid pixels without replacement per image and epoch; same optimizer and image order; seed offset 30000 for pixel RNG",
        "guide": {"sigma_log_m": GUIDE_SIGMA, "neighborhood": "four original bilinear neighbors",
                  "use": "replace interpolation of the correction field inside the evaluation crop",
                  "diagnostic": "same two-pixel GT edge band, split by measured rawDepths support"},
        "pre_run_review": {
            "facts_and_sources": "V3, prior review, development manifest and verified historical fold artifacts",
            "experimental_logic": "Matched outer partitions, one change per ablation, inner OOF-only gate targets, per-image course means",
            "unverified_claims": "Ablations are hypotheses; thresholds are project decisions. No new test or cross-domain inference."
        }
    })
    return prior


@torch.no_grad()
def input_features(data, positions, scale, baseline, head):
    batches = []
    for batch in positions.split(spatial.BATCH):
        pooled = data.pooled[batch]
        field = head(data.features[batch], pooled)
        variance, mean = torch.var_mean(field, dim=(1, 2), correction=0)
        batches.append(torch.column_stack((
            (scale[batch] / baseline[batch]).log(), pooled[:, -2], pooled[:, -1], mean, variance.sqrt(),
        )).cpu().numpy())
    return np.concatenate(batches)


def fit_gate(features, scores):
    center = features.mean(axis=0)
    spread = features.std(axis=0).clip(1e-6)
    design = (features - center) / spread
    camera = GATE_ACTIONS.index("camera")
    error = scores[:, :, 0]
    cost = error + TAIL_COST * np.maximum(error - error[:, camera, None] - TAIL_START, 0.)
    target = (cost[:, :-1] - cost[:, -1:])
    intercept = target.mean(axis=0)
    n = len(features)
    coefficient = np.linalg.solve(design.T @ design / n + RIDGE * np.eye(design.shape[1]),
                                  design.T @ (target - intercept) / n)
    return center, spread, intercept, coefficient


def gate_actions(features, params):
    center, spread, intercept, coefficient = params
    differences = (features - center) / spread @ coefficient + intercept
    best = differences.argmin(axis=1)
    return np.where(differences[np.arange(len(best)), best] < -SWITCH_MARGIN, best, len(GATE_ACTIONS) - 1)


def train_gate(data, focal, outer, nested):
    universe = set(outer["fit_indices"])
    seen, features, measurements = set(), [], []
    for inner in nested["inner_folds"]:
        ids, val_ids = inner["fit_indices"], inner["validation_indices"]
        spatial.verify_fold(data, ids, val_ids, universe)
        assert len(ids) == 424 and len(val_ids) == 212 and not seen.intersection(val_ids)
        seen.update(val_ids)
        fit, val = data.positions(ids), data.positions(val_ids)
        camera = spatial.scales_for_camera(focal, inner["camera_fit"])
        baseline = constant_scale(data, inner["global_B_fit"])
        seed = spatial.SEED + 100 * outer["fold"] + inner["inner_fold"]
        head, _ = spatial.train_head(data, fit, camera, "mlp_field", seed)
        features.append(input_features(data, val, camera, baseline, head))
        measurements.append(np.stack([
            spatial.score(data, val, baseline)[0], spatial.score(data, val, camera)[0],
            *[spatial.score(data, val, camera, head, strength)[0] for strength in (.5, .75, 1.)],
        ], axis=1))
    assert seen == universe
    return fit_gate(np.concatenate(features), np.concatenate(measurements))


class ResampledDevelopment:
    """Expose the same trainer interface and refresh only the pixel samples per epoch."""

    def __init__(self, data, fit, seed):
        self.features, self.pooled, self.variances = data.features, data.pooled, data.variances
        self.fit = fit
        self.seed = seed + 30000
        self.n = len(data.indices)
        size = (self.n, spatial.PIXELS)
        self.sample_prediction = torch.empty(size, device=DEVICE)
        self.sample_truth = torch.empty(size, device=DEVICE)
        self.weight = torch.empty((self.n, 4, spatial.PIXELS), device=DEVICE)
        self._index = torch.empty((self.n, 4, spatial.PIXELS), dtype=torch.long, device=DEVICE)
        crop_truth = data.truth[fit][CROP].flatten(1)
        self.truth = crop_truth
        self.prediction = data.prediction[fit][CROP].flatten(1)
        valid = (torch.isfinite(crop_truth) & (crop_truth > MIN_DEPTH_M) &
                 (crop_truth < MAX_DEPTH_M)).cpu().numpy()
        self.pixels = [np.flatnonzero(row) if not row.all() else None for row in valid]

    def refresh(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        positions = np.stack([rng.choice(self.truth.shape[1] if pool is None else pool,
                                        size=spatial.PIXELS, replace=False) for pool in self.pixels])
        index, weights = spatial.bilinear_indices(positions)
        take = torch.from_numpy(positions).to(DEVICE)
        self._index[self.fit] = torch.from_numpy(index).to(DEVICE)
        self.weight[self.fit] = torch.from_numpy(weights).to(DEVICE)
        self.sample_prediction[self.fit] = self.prediction.gather(1, take)
        self.sample_truth[self.fit] = self.truth.gather(1, take)


def fit_resampled(data, fit, scale, seed):
    resampled = ResampledDevelopment(data, fit, seed)
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    pools = data.pooled[fit]
    head = spatial.ResidualHead(
        "mlp_field", pools.mean(dim=0), pools.std(dim=0, correction=0).clamp_min(1e-3),
        data.variances[fit].mean(dim=0).sqrt().clamp_min(1e-3),
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=spatial.LR, weight_decay=spatial.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spatial.EPOCHS, eta_min=spatial.LR / 20)
    fit_cpu = fit.cpu().numpy()
    for epoch in range(spatial.EPOCHS):
        resampled.refresh(epoch)
        order = torch.from_numpy(order_rng.permutation(fit_cpu)).to(DEVICE)
        for batch in order.split(spatial.BATCH):
            optimizer.zero_grad(set_to_none=True)
            grid = head(data.features[batch], data.pooled[batch])
            residual = spatial.sample_grid(grid, resampled._index[batch], resampled.weight[batch])
            prediction = resampled.sample_prediction[batch] * scale[batch, None].float()
            prediction = (prediction * residual.exp()).clamp(MIN_DEPTH_M, MAX_DEPTH_M)
            truth = resampled.sample_truth[batch]
            loss = ((prediction - truth).abs() / truth).mean() + spatial.RESIDUAL_PENALTY * residual.square().mean()
            loss.backward()
            optimizer.step()
        scheduler.step()
        assert torch.isfinite(loss).item()
    return head.eval()


@torch.no_grad()
def score_guided(data, val, scale, head):
    rows, guided_scores, controls = [], [], []
    shape = (EVAL_CROP[0].stop - EVAL_CROP[0].start, EVAL_CROP[1].stop - EVAL_CROP[1].start)
    index, weights = spatial.bilinear_indices(np.arange(np.prod(shape))[None])
    take = torch.from_numpy(index.flatten()).to(DEVICE)
    weights = torch.from_numpy(weights).to(DEVICE)
    with h5py.File(spatial.DATA_PATH, "r") as dataset:
        for batch in val.split(spatial.BATCH):
            raw = data.prediction[batch]
            features = data.features[batch]
            grid = head(features, data.pooled[batch])
            full_scale = raw.double() * scale[batch, None, None]
            target = data.truth[batch]
            control = full_scale * spatial.upsample(grid).double().exp()
            controls.append(spatial.score_batch(control, target))
            raw_log = raw[CROP].flatten(1).clamp_min(1e-6).log()
            tile_log = features[..., -2].float().flatten(1)[:, take].reshape(len(batch), 4, -1)
            difference = (raw_log[:, None] - tile_log).abs()
            # Stabilize the soft weights without changing their normalized ratios.
            guided_weights = torch.softmax(weights.log() - difference / GUIDE_SIGMA, dim=1)
            field = (guided_weights * grid.flatten(1)[:, take].reshape(len(batch), 4, -1)).sum(dim=1)
            corrected = control.clone()
            corrected[CROP] = full_scale[CROP] * field.reshape(len(batch), *shape).double().exp()
            assert torch.isfinite(corrected).all()
            measured = spatial.score_batch(corrected, target)
            direct = evaluate_nyu_depth(corrected[0].cpu().numpy(), target[0].cpu().numpy())
            assert np.allclose(measured[0], [direct[key] for key in METRICS], rtol=0, atol=1e-12)
            guided_scores.append(measured)
            for pos, gt, cp, gp in zip(batch.cpu().numpy(), target.cpu().numpy(),
                                       control[CROP].cpu().numpy(), corrected[CROP].cpu().numpy()):
                image = int(data.indices[pos])
                raw_gt = np.asarray(dataset["rawDepths"][image]).T[EVAL_CROP]
                assert raw_gt.shape == shape
                measured_gt = np.isfinite(raw_gt) & (raw_gt > 0)
                _, boundary, interior = region_masks(gt)
                gt = gt[EVAL_CROP].astype(np.float64)
                for region, mask in (("boundary", boundary[EVAL_CROP]), ("interior", interior[EVAL_CROP]),
                                     ("boundary_raw_supported", boundary[EVAL_CROP] & measured_gt),
                                     ("boundary_raw_missing", boundary[EVAL_CROP] & ~measured_gt)):
                    count = int(mask.sum())
                    if count:
                        row = {"python_index": image, "region": region, "pixels": count}
                        for key, pred in (("bilinear_abs_rel", cp), ("guided_abs_rel", gp)):
                            row[key] = float((np.abs(pred[mask].clip(MIN_DEPTH_M, MAX_DEPTH_M) - gt[mask]) /
                                              gt[mask]).mean())
                        rows.append(row)
    return np.concatenate(guided_scores), np.concatenate(controls), rows


def summarize(results, data, output):
    means = {key: array.mean(axis=0) for key, array in results.items()}
    control = means["camera_mlp_100"]
    baseline = means["global_B"]
    camera = results["camera"][:, 0]
    count = int(np.ceil(len(camera) * .10))
    tail = {key: float(np.sort(array[:, 0] - camera)[-count:].mean()) for key, array in results.items()}
    worsening = {key: int(np.sum(array[:, 0] > camera)) for key, array in results.items()}
    relative = {key: float(1 - mean[0] / baseline[0]) for key, mean in means.items()}

    def mean_checks(key, ref):
        loss = (means[key] - ref) * -spatial.SCORE_SIGN
        return {"all_three_better_than_B": bool(np.all((means[key] - baseline) * spatial.SCORE_SIGN > 0)),
                "absrel_gain_B_ge_10pct": relative[key] >= MIN_RELATIVE_GAIN,
                "within_practical_mean_margins": bool(np.all(loss <= PRACTICAL_LOSS))}

    decisions = {}
    for key in CANDIDATES:
        checks = mean_checks(key, control)
        checks["tail_gain_ge_threshold"] = tail["camera_mlp_100"] - tail[key] >= MIN_TAIL_GAIN
        if key in PAIRED_CONTROL:
            second = mean_checks(PAIRED_CONTROL[key], means["camera_mlp_seed2"])
            checks.update({"second_seed_" + name: result for name, result in second.items()})
        decisions[key] = checks
    eligible = [key for key, checks in decisions.items() if all(checks.values())]
    selected = min(eligible, key=lambda key: means[key][0]) if eligible else None
    _, scene_ids = np.unique(data.scenes, return_inverse=True)
    comparisons = {key: spatial.compare(results[key], results["camera_mlp_100"], scene_ids)
                   for key in CANDIDATES}
    save_json(output / "summary.json", {
        "images": len(data.indices), "scenes": len(set(data.scenes)), "tail_images": count,
        "metrics": {key: dict(zip(METRICS, row.tolist())) for key, row in means.items()},
        "tail_mean_AbsRel_increase_vs_camera": tail, "AbsRel_worse_than_camera_images": worsening,
        "relative_AbsRel_gain_vs_B": relative, "checks": decisions, "eligible": eligible,
        "development_selection": selected, "formal_frozen_model_replaced": False,
        "scene_bootstrap_vs_matched_current": comparisons,
        "test_images_predictions_or_metrics_read": False,
    })


def run(output):
    spatial.require_runtime()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    prior = fixed_plan(output)
    data = spatial.Development(FEATURES)
    with np.load(prior["features.npz"], allow_pickle=False) as cache:
        assert np.array_equal(cache["indices"], data.indices)
        focal = cache["focal"]
    outer_folds = spatial.read_json(prior["outer_folds.json"])
    nested_folds = {row["outer_fold"]: row for row in spatial.read_json(prior["inner_folds.json"])}
    with (FINAL / "development_per_image.csv").open(newline="", encoding="utf-8") as stream:
        historical = {(int(row["python_index"]), row["method"]): row for row in csv.DictReader(stream)}
    results = {key: np.full((len(data.indices), len(METRICS)), np.nan) for key in METHODS}
    fold_number = np.full(len(data.indices), -1)
    actions, guide_rows, scope = {}, [], []
    for outer in outer_folds:
        number = outer["fold"]
        fit_ids, val_ids = outer["fit_indices"], outer["validation_indices"]
        spatial.verify_fold(data, fit_ids, val_ids, set(data.indices))
        assert len(fit_ids) == 636 and len(val_ids) == 159
        fit, val = data.positions(fit_ids), data.positions(val_ids)
        positions = val.cpu().numpy()
        assert (fold_number[positions] == -1).all()
        fold_number[positions] = number
        gate = train_gate(data, focal, outer, nested_folds[number])
        b = constant_scale(data, outer["global_B_fit"])
        camera = spatial.scales_for_camera(focal, outer["camera_reference"])
        seed, second_seed = [spatial.SEED + 100 * number + offset for offset in SEED_OFFSETS]
        head, _ = spatial.train_head(data, fit, camera, "mlp_field", seed)
        fold_scores = {
            "global_B": spatial.score(data, val, b)[0], "camera": spatial.score(data, val, camera)[0],
            **{key: spatial.score(data, val, camera, head, strength)[0]
               for key, strength in zip(GATE_ACTIONS[2:], (.5, .75, 1.))},
        }
        for key, old_key in (("global_B", "global_B"), ("camera", "camera_scale"), ("camera_mlp_100", "mlp_field:1")):
            rows = [historical[index, old_key] for index in val_ids]
            assert all(int(row["fold"]) == number for row in rows)
            expected = np.array([[float(row[metric]) for metric in METRICS] for row in rows])
            assert np.allclose(fold_scores[key], expected, rtol=0, atol=1e-12), (key, number)
        choice = gate_actions(input_features(data, val, camera, b, head), gate)
        actions.update(zip(val_ids, (GATE_ACTIONS[index] for index in choice)))
        options = np.stack([fold_scores[key] for key in GATE_ACTIONS], axis=1)
        fold_scores["nested_gate"] = options[np.arange(len(choice)), choice]
        for key, start, architecture, model_seed in (
            ("B_mlp_100", b, "mlp_field", seed), ("camera_linear_100", camera, "linear_field", seed),
            ("camera_mlp_seed2", camera, "mlp_field", second_seed),
            ("B_mlp_seed2", b, "mlp_field", second_seed),
            ("camera_linear_seed2", camera, "linear_field", second_seed),
        ):
            other, _ = spatial.train_head(data, fit, start, architecture, model_seed)
            fold_scores[key] = spatial.score(data, val, start, other, 1.)[0]
        resampled = fit_resampled(data, fit, camera, seed)
        fold_scores["camera_mlp_resampled"] = spatial.score(data, val, camera, resampled, 1.)[0]
        guided, control, regions = score_guided(data, val, camera, head)
        assert np.array_equal(control, fold_scores["camera_mlp_100"])
        guide_rows.extend(regions)
        fold_scores["camera_mlp_guided"] = guided
        assert set(fold_scores) == set(METHODS)
        for key, values in fold_scores.items():
            results[key][positions] = values
        scope.append({"outer_fold": number, "seeds": [seed, second_seed],
                      "fit_indices": fit_ids, "validation_indices": val_ids,
                      "gate_inner_fit_and_validation": [{k: i[k] for k in ("inner_fold", "fit_indices", "validation_indices")}
                                                         for i in nested_folds[number]["inner_folds"]],
                      "gate_parameters": [item.tolist() for item in gate]})
        print(f"Completed paired development fold {number + 1}/5, {len(actions)} nested holdout actions.", flush=True)
    assert (fold_number >= 0).all() and len(actions) == len(data.indices) == 795
    assert all(np.isfinite(array).all() for array in results.values())
    save_csv(output / "per_image_metrics.csv", [
        {"python_index": int(index), "scene": data.scenes[p], "fold": int(fold_number[p]), "method": key,
         "gate_action": actions[index] if key == "nested_gate" else "", **dict(zip(METRICS, array[p]))}
        for key, array in results.items() for p, index in enumerate(data.indices)
    ])
    save_csv(output / "boundary_by_image.csv", guide_rows)
    save_json(output / "folds.json", scope)
    summarize(results, data, output)
    save_json(output / "completion.json", {
        "status": "complete", "completed_utc": utc(),
        "artifacts_sha256": {path.name: spatial.sha256_file(path) for path in output.iterdir()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, default=ADJUSTMENT / "development")
    run(parser.parse_args().output_dir)
