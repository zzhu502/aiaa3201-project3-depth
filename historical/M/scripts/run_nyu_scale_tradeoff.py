"""Compare global-scale calibration on cached NYU predictions, then freeze and test.

Run with --execute. Outputs are isolated and a completed directory is never replaced.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

import nyu_calibration as calibration
from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample
from nyu_metrics import EVAL_CROP, MIN_DEPTH_M, MAX_DEPTH_M, evaluate_nyu_depth
from run_nyu_calibration import make_folds, read_strings, sha256_file


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/nyu/unidepth_v2_vits14"
METHODS = ("baseline", "absrel_unclipped", "log_l1", "log_l2",
           "clipped_grid", "shrink_025", "shrink_050", "shrink_075")
GRID = np.linspace(0.5, 1.5, 1001)
TOLERANCE = 1e-6


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_rows(split):
    with (BASE / f"{split}_baseline/per_image_metrics.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_pair(dataset, split, row):
    index = int(row["python_index"])
    relative = f"predictions/{index:06d}.npy"
    if row["prediction_file"] != relative:
        raise ValueError("Prediction association mismatch")
    payload = (BASE / f"{split}_baseline" / relative).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["prediction_sha256"]:
        raise ValueError(f"Prediction hash mismatch for {index}")
    prediction = np.load(io.BytesIO(payload), allow_pickle=False)
    rgb, gt = read_nyu_sample(dataset, index)
    for name, array in (("rgb", rgb), ("gt", gt)):
        if hashlib.sha256(array.tobytes()).hexdigest() != row[f"{name}_array_sha256"]:
            raise ValueError(f"{name} hash mismatch for {index}")
    if prediction.shape != gt.shape or not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError(f"Invalid prediction for {index}")
    return prediction, gt


def clipped_curve(prediction, gt, item, scales):
    """Exact pixel mean at each supplied scale using sorted prefix sums."""
    g = gt[EVAL_CROP].astype(np.float64)
    valid = np.isfinite(g) & (g > MIN_DEPTH_M) & (g < MAX_DEPTH_M)
    g = g[valid]
    p = prediction[EVAL_CROP].astype(np.float64)[valid]
    count = len(g)
    weights = np.r_[0.0, item.absrel_prefix]
    position = np.searchsorted(item.ratios, scales, side="right")
    raw = scales * (2 * weights[position] - weights[-1]) + count - 2 * position
    order = np.argsort(p)
    p, g = p[order], g[order]
    inv_gt = np.r_[0.0, np.cumsum(1 / g)]
    ratios = np.r_[0.0, np.cumsum(p / g)]
    low = np.searchsorted(p, MIN_DEPTH_M / scales, side="left")
    high = np.searchsorted(p, MAX_DEPTH_M / scales, side="right")
    low_correction = MIN_DEPTH_M * inv_gt[low] - scales * ratios[low]
    high_correction = scales * (ratios[-1] - ratios[high]) - MAX_DEPTH_M * (inv_gt[-1] - inv_gt[high])
    return (raw - low_correction - high_correction) / count


def grid_scale(curves):
    scores = np.mean(curves, axis=0)
    best = int(np.argmin(scores))
    if best in (0, len(GRID) - 1):
        raise ValueError("Grid optimum reaches search boundary")
    return float(GRID[best])


def scales_for(items, curves):
    scales = {"baseline": 1.0}
    for method in calibration.METHODS:
        scales[method] = calibration.fit_scale(items, method)["scale"]
    scales["clipped_grid"] = grid_scale(curves)
    for method, strength in (("shrink_025", .25), ("shrink_050", .5), ("shrink_075", .75)):
        scales[method] = 1 + strength * (scales["clipped_grid"] - 1)
    return scales


def summarise(rows):
    delta = np.array([r["absrel_change"] for r in rows])
    worst_count = math.ceil(.05 * len(rows))
    return {
        "images": len(rows),
        **{key: float(np.mean([r[key] for r in rows])) for key in ("abs_rel", "rmse_m", "delta1")},
        "improved": int((delta < -TOLERANCE).sum()),
        "worsened": int((delta > TOLERANCE).sum()),
        "tied": int((np.abs(delta) <= TOLERANCE).sum()),
        "mean_positive_change": float(np.maximum(delta, 0).mean()),
        "worst_5pct_mean_change": float(np.sort(delta)[-worst_count:].mean()),
        "worst_5pct_images": worst_count,
    }


def evaluate(dataset, split, manifest, assignments, scenes):
    records = []
    for row in manifest:
        index = int(row["python_index"])
        prediction, gt = read_pair(dataset, split, row)
        baseline = evaluate_nyu_depth(prediction, gt)
        for key in ("abs_rel", "rmse_m", "delta1"):
            if abs(baseline[key] - float(row[key])) > 1e-12:
                raise ValueError(f"Baseline metric mismatch for {index}")
        for method, scale in assignments[index].items():
            metric = evaluate_nyu_depth(prediction.astype(np.float64) * scale, gt)
            records.append({"python_index": index, "scene": scenes[index], "method": method,
                            "scale": scale, **metric,
                            "absrel_change": metric["abs_rel"] - baseline["abs_rel"]})
    return records


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = BASE / "scale_tradeoff"
    if not args.execute:
        print(f"Use --execute to create {output}")
        return
    output.mkdir(exist_ok=False)
    save_json(output / "protocol.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "methods": METHODS, "grid_min": .5, "grid_max": 1.5, "grid_step": .001,
        "selection": "Minimum OOF AbsRel, within 1e-6 choose smaller worst-5%-change, then RMSE, then higher delta1",
        "selection_absrel_tolerance": TOLERANCE,
        "scope": "One global scalar. Scene-grouped OOF is development selection. Test set has been inspected in earlier studies.",
        "input_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
                         (Path(__file__), DATA_PATH, SPLIT_PATH, ROOT / "scripts/nyu_metrics.py",
                          ROOT / "scripts/nyu_calibration.py", BASE / "development_baseline/per_image_metrics.csv")},
    })
    splits = load_nyu_splits()
    manifest = read_rows("development")
    indices = [int(r["python_index"]) for r in manifest]
    if indices != splits["development"].tolist():
        raise ValueError("Development indices mismatch")
    items, curves = [], []
    with h5py.File(DATA_PATH, "r") as dataset:
        scenes = read_strings(dataset, "scenes")
        if {scenes[i] for i in indices} & {scenes[i] for i in splits["test"]}:
            raise ValueError("Development/test scene overlap")
        folds = make_folds(indices, scenes)
        for position, row in enumerate(manifest):
            prediction, gt = read_pair(dataset, "development", row)
            item = calibration.prepare_fit_data(prediction, gt)
            curve = clipped_curve(prediction, gt, item, GRID)
            # Independent checks cover lower/upper clipping and the optimum region.
            for k in (0, 437, 500, 1000):
                exact = evaluate_nyu_depth(prediction.astype(np.float64) * GRID[k], gt)["abs_rel"]
                if abs(exact - curve[k]) > 1e-10:
                    raise ValueError("Prefix-sum curve disagrees with metric implementation")
            items.append(item)
            curves.append(curve)
            if (position + 1) % 100 == 0:
                print(f"Prepared {position + 1}/795", flush=True)
        curves = np.array(curves)
        np.savez_compressed(output / "development_curves.npz", indices=indices, scales=GRID, abs_rel=curves)
        position_by_id = {index: pos for pos, index in enumerate(indices)}
        assignments, fold_records = {}, []
        for fold in folds:
            positions = [position_by_id[i] for i in fold["fit_indices"]]
            scales = scales_for([items[p] for p in positions], curves[positions])
            for index in fold["validation_indices"]:
                assignments[index] = scales
            fold_records.append({"fold": fold["fold"], "fit_indices": fold["fit_indices"],
                                 "validation_indices": fold["validation_indices"], "scales": scales})
        save_json(output / "folds.json", fold_records)
        print("Evaluating development candidates", flush=True)
        records = evaluate(dataset, "development", manifest, assignments, scenes)
        save_csv(output / "development_per_image.csv", records)
        summaries = {m: summarise([r for r in records if r["method"] == m]) for m in METHODS}
        historical = json.loads((BASE / "calibration_cv/summary.json").read_text())["mean_out_of_fold_metrics"]
        for method in ("baseline", *calibration.METHODS):
            for key in ("abs_rel", "rmse_m", "delta1"):
                if abs(summaries[method][key] - historical[method][key]) > 1e-10:
                    raise ValueError("Historical OOF results failed reproduction")
        candidates = [m for m in METHODS if m != "baseline"]
        best = min(summaries[m]["abs_rel"] for m in candidates)
        eligible = [m for m in candidates if summaries[m]["abs_rel"] <= best + TOLERANCE]
        selected = min(eligible, key=lambda m: (summaries[m]["worst_5pct_mean_change"],
                                              summaries[m]["rmse_m"], -summaries[m]["delta1"], m))
        full_scales = scales_for(items, curves)
        save_json(output / "development_summary.json", {"selected_method": selected, "methods": summaries})
        save_json(output / "frozen_scales.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
                  "selected_method": selected, "selected_scale": full_scales[selected],
                  "scales": full_scales, "fit_indices": indices,
                  "evaluation_rows": "All predeclared candidates are frozen before test evaluation; selection uses development only"})
        print(f"Frozen {selected}: {full_scales[selected]:.12f}", flush=True)
        del items
        test_manifest = read_rows("test")
        test_indices = [int(r["python_index"]) for r in test_manifest]
        if test_indices != splits["test"].tolist():
            raise ValueError("Test indices mismatch")
        records = evaluate(dataset, "test", test_manifest,
                           {i: full_scales for i in test_indices}, scenes)
        save_csv(output / "test_per_image.csv", records)
        summaries = {m: summarise([r for r in records if r["method"] == m]) for m in METHODS}
        save_json(output / "test_summary.json", {"selected_method": selected, "methods": summaries})
    save_json(output / "completion.json", {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "artifacts_sha256": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}})
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
