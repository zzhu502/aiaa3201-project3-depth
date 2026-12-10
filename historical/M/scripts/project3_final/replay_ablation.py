"""Replay all development ablations with the archived per-fold scale fits."""

import argparse
from pathlib import Path

import numpy as np

from audit_ablation import EVIDENCE, by_key, require, verify_development
from common import METRICS, read_csv, read_json, verify_files, write_json
from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits
from reproduce import DATA_SHA256, SPLIT_SHA256, development_inputs
from spatial_residual_adjustment import run_development as ablation


def score_fold(data, focal, outer, nested):
    spatial = ablation.spatial
    number = outer["fold"]
    fit, held = (data.positions(outer[key]) for key in ("fit_indices", "validation_indices"))
    baseline = ablation.constant_scale(data, outer["global_B_fit"])
    camera = spatial.scales_for_camera(focal, outer["camera_reference"])
    gate = ablation.train_gate(data, focal, outer, nested)
    seed, second = [spatial.SEED + 100 * number + offset for offset in ablation.SEED_OFFSETS]
    head, _ = spatial.train_head(data, fit, camera, "mlp_field", seed)
    values = {
        "global_B": spatial.score(data, held, baseline)[0],
        "camera": spatial.score(data, held, camera)[0],
    }
    for method, strength in zip(ablation.GATE_ACTIONS[2:], (.50, .75, 1.)):
        values[method] = spatial.score(data, held, camera, head, strength)[0]
    choice = ablation.gate_actions(ablation.input_features(data, held, camera, baseline, head), gate)
    values["nested_gate"] = np.stack([values[key] for key in ablation.GATE_ACTIONS], axis=1)[np.arange(len(choice)), choice]
    guided, control, _ = ablation.score_guided(data, held, camera, head)
    require(np.array_equal(control, values["camera_mlp_100"]), "Guided interpolation control differed.")
    values["camera_mlp_guided"] = guided
    resampled = ablation.fit_resampled(data, fit, camera, seed)
    values["camera_mlp_resampled"] = spatial.score(data, held, camera, resampled, 1.)[0]
    for name, start, architecture, train_seed in (
        ("B_mlp_100", baseline, "mlp_field", seed),
        ("camera_linear_100", camera, "linear_field", seed),
        ("camera_mlp_seed2", camera, "mlp_field", second),
        ("B_mlp_seed2", baseline, "mlp_field", second),
        ("camera_linear_seed2", camera, "linear_field", second),
    ):
        model, _ = spatial.train_head(data, fit, start, architecture, train_seed)
        values[name] = spatial.score(data, held, start, model, 1.)[0]
        if name == "camera_mlp_seed2":
            confirmed = spatial.score(data, held, start, model, .75)[0]
    actions = [ablation.GATE_ACTIONS[index] for index in choice]
    return held.cpu().numpy(), values, confirmed, actions, gate


def replay(output):
    verify_development(EVIDENCE, official_split=True)
    verify_files(DATA_PATH.parent, {DATA_PATH.name: DATA_SHA256, SPLIT_PATH.name: SPLIT_SHA256})
    spatial = ablation.spatial
    spatial.require_runtime()
    spatial.torch.set_num_threads(2)
    spatial.torch.use_deterministic_algorithms(False)
    output.mkdir(parents=True, exist_ok=False)
    indices = load_nyu_splits()["development"]
    data, _, focal, _, _ = development_inputs(indices)
    historical = by_key(read_csv(EVIDENCE / "development/per_image_metrics.csv"), "method")
    prior_confirmation = by_key(read_csv(EVIDENCE / "confirmation/per_image_metrics.csv"), "strength")
    originals = read_json(EVIDENCE / "development/folds.json")
    outer = read_json(EVIDENCE / "scale_fits/outer_folds.json")
    nested = {row["outer_fold"]: row for row in read_json(EVIDENCE / "scale_fits/inner_folds.json")}
    require(all(data.scenes[p] == historical["global_B", i]["scene"] for p, i in enumerate(indices)),
            "Archived scene labels differ from the labeled NYU file.")
    result = {key: np.full((len(indices), len(METRICS)), np.nan) for key in ablation.METHODS}
    confirmation = np.full_like(result["camera"], np.nan)
    fold_number = np.full(len(indices), -1)
    gate_actions = {}
    gate_parameter_delta = 0.
    for fold, original in zip(outer, originals):
        number = fold["fold"]
        positions, values, confirmed, actions, gate = score_fold(data, focal, fold, nested[number])
        for key, scores in values.items():
            result[key][positions] = scores
        confirmation[positions] = confirmed
        fold_number[positions] = number
        gate_actions.update(zip(fold["validation_indices"], actions))
        gate_parameter_delta = max(gate_parameter_delta, *(float(np.max(np.abs(current - stored)))
                                   for current, stored in zip(gate, original["gate_parameters"])))
        print(f"Replayed development fold {number + 1}/5.", flush=True)
    require((fold_number >= 0).all() and np.isfinite(confirmation).all() and
            all(np.isfinite(scores).all() for scores in result.values()), "Incomplete development replay.")
    ablation.save_csv(output / "per_image_metrics.csv", [
        {"python_index": int(i), "scene": data.scenes[p], "fold": int(fold_number[p]), "method": key,
         "gate_action": gate_actions[i] if key == "nested_gate" else "", **dict(zip(METRICS, scores[p]))}
        for key, scores in result.items() for p, i in enumerate(indices)
    ])
    ablation.save_csv(output / "confirmation_per_image_metrics.csv", [
        {"python_index": int(i), "scene": data.scenes[p], "strength": strength, **dict(zip(METRICS, scores[p]))}
        for strength, scores in (("1.0", result["camera_mlp_seed2"]), ("0.75", confirmation))
        for p, i in enumerate(indices)
    ])
    ablation.summarize(result, data, output)
    differences = {}
    for name, scores in {**result, "seed2_alpha_075": confirmation}.items():
        source, key = (prior_confirmation, "0.75") if name == "seed2_alpha_075" else (historical, name)
        reference = np.array([[float(source[key, i][metric]) for metric in METRICS] for i in indices])
        differences[name] = dict(zip(METRICS, np.max(np.abs(scores - reference), axis=0).tolist()))
    comparison = {
        "scope": "Development images only. Refitted residual heads and ridge gates; reused archived per-fold scale fits.",
        "images": len(indices),
        "max_absolute_difference_vs_archived_per_image": differences,
        "gate_actions_differ": sum(gate_actions[i] != historical["nested_gate", i]["gate_action"] for i in indices),
        "max_absolute_gate_parameter_difference": gate_parameter_delta,
        "development_selection": read_json(output / "summary.json")["development_selection"],
    }
    write_json(output / "archive_comparison.json", comparison)
    print(f"Compared all replayed rows and gate actions with the archive in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="An unused output directory.")
    replay(parser.parse_args().output_dir)
