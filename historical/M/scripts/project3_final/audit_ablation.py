"""Rebuild the NYU development ablation table from the archived out-of-fold scores."""

import argparse
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np

from common import METRICS, ROOT, read_csv, read_json, sha256_file, verify_files
from run_nyu_camera_depth_independent import compare


EVIDENCE = ROOT / "reports/nyu_ablation"
TABLE = {
    "global_B": "Strict 5.3B",
    "camera": "Camera scale",
    "camera_mlp_100": r"Spatial MLP, $\alpha=1$",
    "camera_mlp_050": r"Spatial MLP, $\alpha=0.50$",
    "camera_mlp_075": r"Spatial MLP, $\alpha=0.75$",
    "nested_gate": "Nested gate",
    "B_mlp_100": "Strict B + MLP",
    "camera_linear_100": "Camera + linear",
    "camera_mlp_resampled": "Epoch-wise re-sampling",
    "camera_mlp_guided": "Depth-guided interpolation",
}
REPEATED = {"B_mlp_100": "B_mlp_seed2", "camera_linear_100": "camera_linear_seed2"}
SECOND_CONTROL = "camera_mlp_seed2"
DIRECTION = np.array([1., 1., -1.])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_numbers(actual, expected, label):
    require(np.allclose(actual, expected, rtol=0, atol=1e-12), f"Recorded numbers differ: {label}")


def by_key(rows, column):
    values = {(row[column], int(row["python_index"])): row for row in rows}
    require(len(values) == len(rows), "Duplicate development score keys.")
    return values


def scores(rows, keys, indices):
    require(set(rows) == {(key, index) for key in keys for index in indices}, "Incomplete score matrix.")
    values = {key: np.array([[float(rows[key, i][metric]) for metric in METRICS] for i in indices]) for key in keys}
    for key, matrix in values.items():
        require(np.isfinite(matrix).all() and (matrix >= 0).all() and (matrix[:, 2] <= 1).all(),
                f"Invalid development scores: {key}")
    return values


def check_split(fit_ids, held_ids, universe, scene, holdout_size):
    fit, held = set(fit_ids), set(held_ids)
    require(len(fit) == len(fit_ids) and len(held) == len(held_ids) == holdout_size, "Duplicate or missing fold IDs.")
    require(not (fit & held) and fit | held == universe, "Fold IDs do not partition their fitting universe.")
    require({scene[i] for i in fit}.isdisjoint(scene[i] for i in held), "A scene crosses a fold boundary.")
    return held


def check_folds(evidence, archived, rows, indices, methods, actions):
    scene = {i: rows["global_B", i]["scene"] for i in indices}
    outer = {row["fold"]: row for row in read_json(evidence / "scale_fits/outer_folds.json")}
    inner = {row["outer_fold"]: row["inner_folds"] for row in read_json(evidence / "scale_fits/inner_folds.json")}
    require(set(outer) == set(inner) == set(range(5)), "Missing original scale-fitting folds.")
    require([row["outer_fold"] for row in archived] == list(range(5)), "Missing archived ablation folds.")
    seen = set()
    for fold in archived:
        number = fold["outer_fold"]
        fit, held = fold["fit_indices"], fold["validation_indices"]
        require(all(fold[key] == outer[number][key] for key in ("fit_indices", "validation_indices")),
                f"Scale and ablation outer folds disagree: {number}")
        validation = check_split(fit, held, set(indices), scene, 159)
        require(seen.isdisjoint(validation), "A development image occurs in multiple outer holdouts.")
        seen.update(validation)
        inner_folds = fold["gate_inner_fit_and_validation"]
        require([sub["inner_fold"] for sub in inner_folds] == list(range(3)), "Missing inner gate fold.")
        inner_seen = set()
        for subset, original in zip(inner_folds, inner[number]):
            require(all(subset[key] == original[key] for key in subset), "Original gate fitting folds differ.")
            held_inner = check_split(subset["fit_indices"], subset["validation_indices"], set(fit), scene, 212)
            require(inner_seen.isdisjoint(held_inner), "A development image occurs in multiple inner holdouts.")
            inner_seen.update(held_inner)
        require(inner_seen == set(fit), "Inner holdouts do not cover the outer fitting set.")
        for i in held:
            require(all(rows[key, i]["scene"] == scene[i] and int(rows[key, i]["fold"]) == number
                        for key in methods), f"Wrong archived scene or fold for image {i}.")
            gate = rows["nested_gate", i]
            action = gate["gate_action"]
            require(action in actions and all(gate[key] == rows[action, i][key] for key in METRICS),
                    f"The gate row does not match its selected prediction for image {i}.")
    require(seen == set(indices), "Outer holdouts do not cover the development set.")
    return scene


def check_selection(protocol, summary, values, scene_by_index):
    means = {key: value.mean(axis=0) for key, value in values.items()}
    camera = values["camera"][:, 0]
    count = (len(camera) + 9) // 10
    tails = {key: np.sort(value[:, 0] - camera)[-count:].mean() for key, value in values.items()}
    baseline = means["global_B"]
    scenes = np.unique(list(scene_by_index.values()), return_inverse=True)[1]
    require(summary["images"] == len(camera) and summary["tail_images"] == count
            and summary["scenes"] == len(set(scene_by_index.values()))
            and summary["test_images_predictions_or_metrics_read"] is False, "Wrong recorded development scope.")
    for key, mean in means.items():
        check_numbers(mean, [summary["metrics"][key][m] for m in METRICS], key)
        check_numbers(tails[key], summary["tail_mean_AbsRel_increase_vs_camera"][key], key + " tail")
        check_numbers(1 - mean[0] / baseline[0], summary["relative_AbsRel_gain_vs_B"][key], key + " gain")
        require(int(np.sum(values[key][:, 0] > camera)) == summary["AbsRel_worse_than_camera_images"][key],
                f"Different exact AbsRel regression count: {key}")

    selection = protocol["selection"]
    require(selection["require_all_three_means_better_than_B"], "Unexpected selection rule.")

    def mean_checks(key, control):
        return {
            "all_three_better_than_B": bool(np.all((means[key] - baseline) * DIRECTION < 0)),
            "absrel_gain_B_ge_10pct": bool(1 - means[key][0] / baseline[0] >=
                                         selection["minimum_relative_AbsRel_gain_vs_B"]),
            "within_practical_mean_margins": bool(np.all(
                (means[key] - means[control]) * DIRECTION <= selection["max_mean_loss_vs_current_in_metric_order"])),
        }

    current = "camera_mlp_100"
    eligible = []
    for key in (key for key in TABLE if key not in {"global_B", "camera", current}):
        checks = mean_checks(key, current)
        checks["tail_gain_ge_threshold"] = bool(tails[current] - tails[key] >= selection["minimum_tail_reduction_vs_current"])
        if key in REPEATED:
            checks.update({f"second_seed_{name}": result
                           for name, result in mean_checks(REPEATED[key], SECOND_CONTROL).items()})
        require(checks == summary["checks"][key], f"Different eligibility decision: {key}")
        if all(checks.values()):
            eligible.append(key)
        paired = compare(values[key], values[current], scenes)
        for field in ("mean_difference", "scene_bootstrap_95pct"):
            for metric in METRICS:
                check_numbers(paired[field][metric], summary["scene_bootstrap_vs_matched_current"][key][field][metric],
                              f"{key} {field} {metric}")
    winner = min(eligible, key=lambda key: means[key][0])
    require(eligible == summary["eligible"] and winner == summary["development_selection"] == "camera_mlp_075",
            "Rebuilt selection differs from the archived decision.")
    return means, tails, winner


def check_confirmation(evidence, values, indices, scene, selection, tail_count):
    confirmation = evidence / "confirmation"
    rows = by_key(read_csv(confirmation / "per_image_metrics.csv"), "strength")
    keys = ("1.0", "0.75")
    expected = read_json(confirmation / "summary.json")
    actual = scores(rows, keys, indices)
    require(all(rows[key, i]["scene"] == scene[i] for key in keys for i in indices), "Confirmation scene mismatch.")
    check_numbers(actual["1.0"], values[SECOND_CONTROL], "paired second-seed control")
    means = [actual[key].mean(axis=0) for key in keys]
    tails = [np.sort(actual[key][:, 0] - values["camera"][:, 0])[-tail_count:].mean() for key in keys]
    baseline = values["global_B"].mean(axis=0)
    gain = 1 - means[1][0] / baseline[0]
    for key, mean in zip(keys, means):
        check_numbers(mean, [expected["metrics"][key][m] for m in METRICS], f"confirmation {key}")
    check_numbers(tails, expected["tail_vs_camera_at_1_then_075"], "confirmation tails")
    check_numbers(gain, expected["absrel_relative_gain_vs_B"], "confirmation gain")
    passed = (np.all((means[1] - means[0]) * DIRECTION <= selection["max_mean_loss_vs_current_in_metric_order"])
              and np.all((means[1] - baseline) * DIRECTION < 0)
              and gain >= selection["minimum_relative_AbsRel_gain_vs_B"]
              and tails[0] - tails[1] >= selection["minimum_tail_reduction_vs_current"])
    require(passed and expected["passed"] and expected["new_test_access"] is False,
            "Second-seed confirmation does not meet the recorded criteria.")


def verify_development(evidence, official_split=False):
    development = evidence / "development"
    complete = read_json(development / "completion.json")
    verify_files(development, complete["artifacts_sha256"])
    protocol = read_json(development / "protocol.json")
    confirmation = read_json(evidence / "confirmation/protocol.json")
    recorded, finished, confirmed = (datetime.fromisoformat(value) for value in (
        protocol["recorded_utc"], complete["completed_utc"], confirmation["recorded_utc"]))
    require(complete["status"] == "complete" and recorded < finished < confirmed, "Inconsistent protocol timestamps.")
    sources = protocol["source_sha256"]
    for rel, digest in sources.items():
        name = PurePosixPath(rel).name
        if rel.startswith("scripts/"):
            verify_files(ROOT, {rel: digest})
        if name in {"outer_folds.json", "inner_folds.json"}:
            verify_files(evidence / "scale_fits", {name: digest})
    verify_files(ROOT / "scripts/spatial_residual_adjustment", {"confirm_and_freeze.py": confirmation["source_sha256"]})
    data = read_csv(development / "per_image_metrics.csv")
    indices = [int(row["python_index"]) for row in data if row["method"] == "global_B"]
    require(len(indices) == len(set(indices)) == 795, "Incomplete NYU development ID coverage.")
    if official_split:
        from nyu_data import SPLIT_PATH, load_nyu_splits

        require(sha256_file(SPLIT_PATH) == sources["data/raw/nyuv2/splits.mat"], "Different official splits.mat")
        splits = load_nyu_splits()
        require(indices == splits["development"].tolist() and set(indices).isdisjoint(splits["test"]),
                "The archived development IDs do not match the official split.")
    methods = list(protocol["ablation_methods"])
    require(set(methods) == set(TABLE) | set(REPEATED.values()) | {SECOND_CONTROL}, "Unexpected methods in protocol.")
    keyed = by_key(data, "method")
    values = scores(keyed, methods, indices)
    scene = check_folds(evidence, read_json(development / "folds.json"), keyed, indices, methods,
                        protocol["gate"]["actions_in_tie_order"])
    summary = read_json(development / "summary.json")
    means, tails, winner = check_selection(protocol, summary, values, scene)
    check_confirmation(evidence, values, indices, scene, protocol["selection"], summary["tail_images"])
    return means, tails, winner


def table_tex(means, tails, winner):
    rows = []
    for key, title in TABLE.items():
        ab, rm, delta = means[key]
        values = [f"{ab:.5f}", f"{rm:.5f}", f"{100 * delta:.2f}", f"{tails[key]:.5f}"]
        if key == winner:
            values = [r"\textbf{" + value + "}" for value in values]
        rows.append(" & ".join([title, *values]) + r" \\")
    return "\n".join([r"\newcommand{\DevelopmentRows}{%", *rows, "}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-split", action="store_true", help="Also verify the local official splits.mat.")
    parser.add_argument("--table", type=Path, help="Write the LaTeX table rows to a new file.")
    args = parser.parse_args()
    mean, tail, winner = verify_development(EVIDENCE, args.official_split)
    table = table_tex(mean, tail, winner)
    if args.table:
        with args.table.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(table)
    else:
        print(table, end="")
    print(f"Verified {len(mean)} method/seed rows, five outer folds, 15 inner folds, and the paired confirmation.")


if __name__ == "__main__":
    main()
