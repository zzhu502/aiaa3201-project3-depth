"""Score a complete NYU split using the same metric code as the raw baseline."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample
from nyu_metrics import evaluate_nyu_depth


METRICS = ("abs_rel", "rmse_m", "delta1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("development", "test"))
    parser.add_argument("--predictions", required=True, type=Path,
                        help="Directory containing zero-based, six-digit .npy files.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--split-file", type=Path, default=SPLIT_PATH)
    parser.add_argument("--per-image", type=Path, help="Path to a new CSV file.")
    args = parser.parse_args()

    indices = load_nyu_splits(args.split_file)[args.split]
    paths = [args.predictions / f"{index:06d}.npy" for index in indices]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        parser.error(f"{len(missing)} predictions missing, beginning with {missing[:5]}")
    if args.per_image is not None and args.per_image.exists():
        parser.error(f"CSV already exists: {args.per_image}")

    rows = []
    with h5py.File(args.data, "r") as dataset:
        for index, path in zip(indices, paths):
            _, depth_m = read_nyu_sample(dataset, index)
            prediction_m = np.load(path, allow_pickle=False)
            try:
                metrics = evaluate_nyu_depth(prediction_m, depth_m)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}: {error}") from error
            rows.append({
                "python_index": int(index),
                "matlab_index": int(index) + 1,
                **metrics,
            })

    if args.per_image is not None:
        with args.per_image.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps({
        "split": args.split,
        "images": len(rows),
        "mean_per_image_metrics": {
            key: fmean(row[key] for row in rows) for key in METRICS
        },
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
