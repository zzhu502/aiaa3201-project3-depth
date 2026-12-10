"""Check the frozen M head and reproduce the calibration results from per-image records."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import fmean


METRICS = ("abs_rel", "rmse_m", "delta1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_scores(path, methods, expected, count):
    scores = {method: {} for method in methods}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in scores:
                continue
            image = int(row["python_index"])
            if image in scores[method]:
                raise ValueError(f"Duplicate {method} score for image {image}")
            scores[method][image] = {metric: float(row[metric]) for metric in METRICS}
    ids = set(scores[methods[0]])
    if len(ids) != count or any(set(rows) != ids for rows in scores.values()):
        raise ValueError(f"Unpaired image scores in {path}")
    means = {}
    for method, rows in scores.items():
        means[method] = {m: fmean(r[m] for r in rows.values()) for m in METRICS}
        for metric, value in means[method].items():
            if not isclose(value, expected[method][metric], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Mean {metric} differs from the record for {method}")
    return scores, means


def summarize(study):
    frozen = study / "frozen"
    test = study / "reports/nyu_test_075"
    dev = study / "reports/nyu_ablation/development"
    seal = read_json(frozen / "completion.json")["artifacts_sha256"]
    for file in ("model.json", "spatial_weights.npz"):
        if hashlib.sha256((frozen / file).read_bytes()).hexdigest() != seal[file]:
            raise ValueError(f"Frozen M file differs from its seal: {file}")
    model = read_json(frozen / "model.json")
    calibration = read_json(test / "summary.json")
    if (calibration["model_sha256"] != seal["model.json"] or model["weights_sha256"] != seal["spatial_weights.npz"]
            or calibration["strength"] != model["strength"] or model["strength"] != 0.75):
        raise ValueError("The historical test record and frozen M model differ")
    development = read_json(dev / "summary.json")
    rows, dev_means = paired_scores(dev / "per_image_metrics.csv", ("global_B", "camera", "camera_mlp_075"),
                                    development["metrics"], 795)
    test_rows, test_means = paired_scores(test / "per_image_metrics.csv", ("raw", "global_B", "camera_scale", "spatial_residual"),
                                         calibration["methods"], 654)
    if set(rows["camera"]) != set(model["fit_indices"]) or set(test_rows["raw"]) & set(model["fit_indices"]):
        raise ValueError("Development and test IDs differ from the frozen split")
    worse = sum(r["abs_rel"] > rows["camera"][i]["abs_rel"] for i, r in rows["camera_mlp_075"].items())
    if worse != development["AbsRel_worse_than_camera_images"]["camera_mlp_075"]:
        raise ValueError("The paired development regression count differs")
    timing = read_json(test / "efficiency.json")["development_matched_benchmark"]
    ms = timing["measurements"]
    return {
        "development": {"images": 795, "scenes": development["scenes"], "means": dev_means,
                        "images_with_higher_absrel_than_camera": worse},
        "retrospective_test": {"images": 654, "means": test_means,
                               "prior_alpha_one_test_used_before_selection": calibration["prior_alpha_one_test_used_before_selection"]},
        "paired_depth_timing": {"development_images": len(timing["images"]),
                                "mean_overhead_ms": ms["spatial_residual"]["mean_ms"] - ms["raw"]["mean_ms"]},
        "frozen_model_sha256": seal["model.json"], "head_parameters": model["head_parameters"],
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).resolve().parent), indent=2))
