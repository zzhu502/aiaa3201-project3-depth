"""Score a complete NYU split using the same metric code as the raw baseline."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from scripts.shared.nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_depth
from scripts.shared.nyu_metrics import evaluate_nyu_depth


METRICS = ("abs_rel", "rmse_m", "delta1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("development", "test"))
    parser.add_argument("--predictions", required=True, type=Path,
                        help="Six-digit .npy directory or a (N,480,640) stack in official split order.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--split-file", type=Path, default=SPLIT_PATH)
    parser.add_argument("--per-image", type=Path, help="Path to a new CSV file.")
    args = parser.parse_args()

    indices = load_nyu_splits(args.split_file)[args.split]
    stack = None
    if args.predictions.is_file():
        stack = np.load(args.predictions, mmap_mode="r", allow_pickle=False)
        if stack.shape != (len(indices), 480, 640) or stack.dtype != np.float32:
            parser.error("Expected one float32 480x640 depth map for each split ID, in split order")
    if args.per_image is not None and args.per_image.exists():
        parser.error(f"CSV already exists: {args.per_image}")

    rows = []
    with h5py.File(args.data, "r") as dataset:
        for position, index in enumerate(indices):
            depth_m = read_depth(dataset, index)
            prediction_m = (stack[position] if stack is not None else
                            np.load(args.predictions / f"{index:06d}.npy", allow_pickle=False))
            try:
                metrics = evaluate_nyu_depth(prediction_m, depth_m)
            except (TypeError, ValueError) as error:
                raise ValueError(f"NYU ID {index}: {error}") from error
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
