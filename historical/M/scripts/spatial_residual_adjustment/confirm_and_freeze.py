"""Independently check the development decision, then seal its strength-only candidate."""

import csv
from pathlib import Path
import shutil

import numpy as np

from run_development import (
    ADJUSTMENT, CANDIDATES, FEATURES, FINAL, GATE_ACTIONS, METRICS, METHODS, ROOT,
    spatial, torch, utc,
)
from nyu_data import load_nyu_splits
from run_nyu_scale_tradeoff import save_csv, save_json


def read_rows(path, methods, indices):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(row["method"], int(row["python_index"])): row for row in rows}
    assert len(lookup) == len(rows) == len(methods) * len(indices)
    return lookup


def arrays(lookup, indices, methods):
    return {method: np.array([[float(lookup[method, i][metric]) for metric in METRICS] for i in indices])
            for method in methods}


def audit_selection(data, dev_run):
    protocol = spatial.read_json(spatial.checked_file(dev_run, "protocol.json"))
    for path, digest in protocol["source_sha256"].items():
        assert spatial.sha256_file(ROOT / path) == digest, path
    folds = spatial.read_json(spatial.checked_file(dev_run, "folds.json"))
    expected_indices = load_nyu_splits()["development"].tolist()
    lookup = read_rows(spatial.checked_file(dev_run, "per_image_metrics.csv"), METHODS, expected_indices)
    values = arrays(lookup, expected_indices, METHODS)
    summary = spatial.read_json(spatial.checked_file(dev_run, "summary.json"))
    assert summary["test_images_predictions_or_metrics_read"] is False
    seen = set()
    for fold in folds:
        fit, heldout = fold["fit_indices"], fold["validation_indices"]
        spatial.verify_fold(data, fit, heldout, set(expected_indices))
        assert not seen.intersection(heldout) and len(heldout) == 159
        seen.update(heldout)
        seen_inner = set()
        for inner in fold["gate_inner_fit_and_validation"]:
            spatial.verify_fold(data, inner["fit_indices"], inner["validation_indices"], set(fit))
            assert not seen_inner.intersection(inner["validation_indices"])
            seen_inner.update(inner["validation_indices"])
        assert seen_inner == set(fit)
        for index in heldout:
            for method in METHODS:
                row = lookup[method, index]
                assert row["scene"] == data.scenes[data.location[index]]
                assert int(row["fold"]) == fold["outer_fold"]
            chosen = lookup["nested_gate", index]["gate_action"]
            assert chosen in GATE_ACTIONS
            assert all(lookup[chosen, index][key] == lookup["nested_gate", index][key] for key in METRICS)
    assert seen == set(expected_indices)
    assert all(np.isfinite(value).all() for value in values.values())
    means = {method: value.mean(axis=0) for method, value in values.items()}
    camera = values["camera"][:, 0]
    n_tail = (len(expected_indices) + 9) // 10
    tails = {key: np.mean(sorted(value[:, 0] - camera, reverse=True)[:n_tail]) for key, value in values.items()}
    for key in METHODS:
        recorded = [summary["metrics"][key][metric] for metric in METRICS]
        assert np.allclose(means[key], recorded, rtol=0, atol=1e-14)
        assert abs(tails[key] - summary["tail_mean_AbsRel_increase_vs_camera"][key]) <= 1e-14
    selection = protocol["selection"]
    direction = np.array((1., 1., -1.))

    def mean_passes(key, current):
        baseline = means["global_B"]
        value = means[key]
        return (np.all((value - baseline) * direction < 0) and
                1 - value[0] / baseline[0] >= selection["minimum_relative_AbsRel_gain_vs_B"] and
                np.all((value - means[current]) * direction <= selection["max_mean_loss_vs_current_in_metric_order"]))

    repeated = {"B_mlp_100": "B_mlp_seed2", "camera_linear_100": "camera_linear_seed2"}
    eligible = []
    for key in CANDIDATES:
        passed = (mean_passes(key, "camera_mlp_100") and
                  tails["camera_mlp_100"] - tails[key] >= selection["minimum_tail_reduction_vs_current"])
        if key in repeated:
            passed = passed and mean_passes(repeated[key], "camera_mlp_seed2")
        if passed:
            eligible.append(key)
    selected = min(eligible, key=lambda key: means[key][0]) if eligible else None
    assert eligible == summary["eligible"] and selected == summary["development_selection"]
    return folds, selection, values, selected


def confirm_strength(data, folds, focal, camera, expected):
    observed = np.full((len(data.indices), 2, len(METRICS)), np.nan)
    for fold in folds:
        number = fold["outer_fold"]
        fit, val = data.positions(fold["fit_indices"]), data.positions(fold["validation_indices"])
        scale = spatial.scales_for_camera(focal, camera[number]["camera_reference"])
        head, _ = spatial.train_head(data, fit, scale, "mlp_field", fold["seeds"][1])
        positions = val.cpu().numpy()
        for k, strength in enumerate((1., .75)):
            observed[positions, k] = spatial.score(data, val, scale, head, strength)[0]
        print(f"Replayed second-seed strength comparison for fold {number + 1}/5.", flush=True)
    assert np.isfinite(observed).all() and np.allclose(observed[:, 0], expected, rtol=0, atol=1e-12)
    return observed


def main():
    dev = ADJUSTMENT / "development"
    confirm = ADJUSTMENT / "confirmation"
    candidate = ADJUSTMENT / "candidate_development_only"
    confirm.mkdir(exist_ok=False)
    spatial.require_runtime()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    save_json(confirm / "protocol.json", {
        "recorded_utc": utc(), "scope": "795 development images; second paired seed, no reselection",
        "rule": "Confirm 0.75 by the predeclared mean and tail margins versus seed-two strength 1.0, and three means plus 10% AbsRel versus B.",
        "release_scope": "Development-only candidate built from the verified full-fit head and camera scale; change strength only.",
        "source_sha256": spatial.sha256_file(Path(__file__)),
    })
    data = spatial.Development(FEATURES)
    folds, criteria, values, selected = audit_selection(data, dev)
    assert selected == "camera_mlp_075"
    with np.load(spatial.checked_file(spatial.PRIOR_RUN, "features.npz"), allow_pickle=False) as source:
        assert np.array_equal(source["indices"], data.indices)
        focal = source["focal"]
    camera_fold = {row["fold"]: row for row in spatial.read_json(
        spatial.checked_file(spatial.PRIOR_RUN, "outer_folds.json"))}
    observed = confirm_strength(data, folds, focal, camera_fold, values["camera_mlp_seed2"])
    means = observed.mean(axis=0)
    sign = np.array([1., 1., -1.])
    baseline = values["global_B"].mean(axis=0)
    delta = means[1] - means[0]
    relative_gain = 1. - means[1, 0] / baseline[0]
    camera_abs_rel = values["camera"][:, 0, None]
    n_tail = (len(data.indices) + 9) // 10
    tail = np.sort(observed[..., 0] - camera_abs_rel, axis=0)[-n_tail:].mean(axis=0)
    passed = bool(np.all(delta * sign <= criteria["max_mean_loss_vs_current_in_metric_order"]) and
                  tail[0] - tail[1] >= criteria["minimum_tail_reduction_vs_current"] and
                  np.all((means[1] - baseline) * sign < 0) and
                  relative_gain >= criteria["minimum_relative_AbsRel_gain_vs_B"])
    save_csv(confirm / "per_image_metrics.csv", [
        {"python_index": int(index), "scene": data.scenes[p], "strength": strength,
         **dict(zip(METRICS, observed[p, k]))}
        for p, index in enumerate(data.indices) for k, strength in enumerate((1., .75))
    ])
    save_json(confirm / "summary.json", {
        "passed": passed, "new_test_access": False,
        "metrics": {str(strength): dict(zip(METRICS, means[k])) for k, strength in enumerate((1., .75))},
        "absrel_relative_gain_vs_B": relative_gain, "tail_vs_camera_at_1_then_075": tail.tolist(),
    })
    if passed:
        old_complete = spatial.read_json(FINAL / "completion.json")
        for name, digest in old_complete["artifacts_sha256"].items():
            assert spatial.sha256_file(FINAL / name) == digest, name
        config = spatial.read_json(FINAL / "model.json")
        assert config["fit_images"] == len(data.indices) == 795
        assert config["fit_indices"] == data.indices.tolist()
        assert config["test_rgb_gt_predictions_or_metrics_read"] is False
        assert config["strength"] == 1 and config["architecture"] == "mlp_field"
        candidate.mkdir(exist_ok=False)
        shutil.copyfile(FINAL / config["weights"], candidate / config["weights"])
        assert spatial.sha256_file(candidate / config["weights"]) == config["weights_sha256"]
        save_json(candidate / "model.json", {
            **config, "strength": .75, "candidate_sealed_utc": utc(), "scope": "development_only",
            "source_fitted_model_sha256": old_complete["artifacts_sha256"]["model.json"],
            "adjustment_summary_sha256": spatial.sha256_file(dev / "summary.json"),
            "second_seed_summary_sha256": spatial.sha256_file(confirm / "summary.json"),
            "original_fit_reused": True, "candidate_test_evaluated": False,
        })
        save_json(candidate / "completion.json", {
            "status": "frozen_development_candidate", "replaces_existing_test_model": False,
            "artifacts_sha256": {file.name: spatial.sha256_file(file) for file in candidate.iterdir()},
        })
    save_json(confirm / "three_level_review.json", {
        "1_source_facts": {"passed": True, "checks": "V3 and source seals, 795 images, old controls, seed-two replay, one score per image/method."},
        "2_logic": {"passed": True, "checks": "Verified zero scene overlap and full fold coverage; recomputed ranking and all gate choices from sealed validation data. Confirmed strength-only candidate against matched second seed."},
        "3_unverified_information": {"passed": True, "checks": "No new 654 scores. Candidate was selected on the development sample. Paired intervals are descriptive and the two seeds do not establish training variability."},
        "decision": "freeze development candidate" if passed else "keep the original strength; confirmation did not meet the fixed criteria",
    })


if __name__ == "__main__":
    main()
