"""Recompute the native-grid depth timings and historical ablations on CPU."""

import argparse
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np

from scripts.shared.files import ASSET_ROOT, ROOT, read_json

PANEL = ROOT / "scripts/part3/panel.json"
EVIDENCE = ASSET_ROOT / "evidence"
ARMS = ("N0", "N0-single", "L0", "D0", "C0")
ROUNDS = 5


def timing_matrix(rows, method, ids, round_field):
    selected = [r for r in rows if r["method"] == method]
    values = {(int(r[round_field]), int(r["id"])): float(r["ms"]) for r in selected}
    expected = {(i, idx) for i in range(ROUNDS) for idx in ids}
    if len(values) != len(selected) or values.keys() != expected:
        raise ValueError(f"Incomplete or duplicate round/image timings for {method}")
    matrix = np.array([[values[i, idx] for idx in ids] for i in range(ROUNDS)])
    if not np.isfinite(matrix).all() or (matrix <= 0).any():
        raise ValueError(f"Invalid elapsed time for {method}")
    return matrix


def percentiles(matrix):
    p50, p95 = np.percentile(matrix, [50, 95])
    return {"samples": int(matrix.size), "p50_ms": float(p50), "p95_ms": float(p95)}


def depth_summary(rows, panel):
    ids = sorted(p["id"] for p in panel)
    if len(ids) != 24 or len(set(ids)) != 24 or len({p["scene"] for p in panel}) != 24:
        raise ValueError("Expected 24 registered images from distinct development scenes")
    matrices = {arm: timing_matrix(rows, arm, ids, "round") for arm in ARMS}
    stats = {arm: percentiles(matrix) for arm, matrix in matrices.items()}
    # The original paired bootstrap sampled the same rounds and scenes for both arms.
    rng = np.random.default_rng(20261202)
    rounds = rng.integers(ROUNDS, size=(2000, ROUNDS, 1))
    scenes = rng.integers(len(ids), size=(2000, 1, len(ids)))
    native = np.median(matrices["N0-single"][rounds, scenes], axis=(1, 2))
    deployed = np.median(matrices["D0"][rounds, scenes], axis=(1, 2))
    gain = 100 * (1 - stats["D0"]["p50_ms"] / stats["N0-single"]["p50_ms"])
    interval = np.percentile(100 * (1 - deployed / native), [2.5, 97.5])
    return {"arms": stats, "median_reduction_percent": gain, "paired_ci95_percent": interval.tolist()}


# Archive names in the low-resolution study and their names in Table 3.
ABLATIONS = {"fp16": "H0", "full8": "full8", "w16": "w16", "w8": "w8", "int8": "enc8",
             "low": "L0", "legacy": "Texture dynamic gate", "reuse": "2-layer prefix reuse",
             "replay": "Discard and rerun gate"}


def archived_ablations(path):
    with ZipFile(path) as archive:
        with archive.open("official/test_latency.csv") as file:
            times = list(csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig")))
        with archive.open("official/per_image.csv") as file:
            scores = list(csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig")))
        ids = json.loads(archive.read("official/test_latency.json"))["panel"]
        if len(ids) != 24 or len(set(ids)) != 24 or len(scores) != 654 or len({r["id"] for r in scores}) != 654:
            raise ValueError("Unexpected historical timing panel or NYU test split")
        results = {}
        for method, label in ABLATIONS.items():
            stat = percentiles(timing_matrix(times, method, ids, "repeat"))
            memory = json.loads(archive.read(f"memory/{method}.json"))
            # Both executions use the same frozen routing decisions and archived depth scores.
            score_key = "reuse" if method == "replay" else method
            results[label] = {**stat, "extra_mib": memory["peak_increment_mib"], "score_source": score_key,
                              "abs_rel": fmean(float(r[f"{score_key}_abs_rel"]) for r in scores),
                              "delta1_percent": 100 * fmean(float(r[f"{score_key}_delta1"]) for r in scores)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=EVIDENCE / "depth_rotated.csv")
    args = parser.parse_args()
    with args.timings.open(encoding="utf-8-sig", newline="") as file:
        depth = depth_summary(list(csv.DictReader(file)), read_json(PANEL))
    result = {"depth_latency": depth, "historical_low_grid_ablations": archived_ablations(EVIDENCE / "low_grid_ablations.zip")}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
