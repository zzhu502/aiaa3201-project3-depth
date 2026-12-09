"""Predict unaligned metric depth from a single RGB image or an official NYU split."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from scripts.shared.files import staged_directory
from scripts.shared.nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_rgb
from scripts.shared.unidepth import NativeInferBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path, help="480x640 RGB image")
    inputs.add_argument("--split", choices=("development", "test"))
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--split-file", type=Path, default=SPLIT_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="Use the Part 3 TensorRT engine for this run")
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as image:
            rgb = np.array(image.convert("RGB"))
        samples = [(args.image.stem, rgb)]
        dataset = nullcontext()
    else:
        indices = load_nyu_splits(args.split_file)[args.split]
        dataset = h5py.File(args.data, "r")
    with dataset as file, torch.inference_mode(), staged_directory(args.output) as out:
        if args.plan:
            from scripts.part3.engine import PureTRTBackend
            model = PureTRTBackend(args.plan)
        else:
            model = NativeInferBackend()
        if args.split:
            samples = ((f"{i:06d}", read_rgb(file, i)) for i in indices)
        for name, rgb in samples:
            if rgb.shape != (480, 640, 3):
                raise ValueError(f"Expected 480x640 input: {name}")
            depth = model(rgb)
            if depth.shape != (480, 640) or not np.isfinite(depth).all() or np.any(depth <= 0):
                raise ValueError(f"Invalid metric prediction: {name}")
            np.save(out / f"{name}.npy", depth, allow_pickle=False)


if __name__ == "__main__":
    main()
