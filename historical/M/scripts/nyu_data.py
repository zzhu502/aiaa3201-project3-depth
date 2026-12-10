"""Shared NYU split and sample loading.

This module does not load models or write files.
Callers manage the HDF5 file lifetime and choose which split to use.
"""

import operator
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "nyuv2"
DATA_PATH = DATA_DIR / "nyu_depth_v2_labeled.mat"
SPLIT_PATH = DATA_DIR / "splits.mat"
SAMPLE_COUNT = 1449


def load_nyu_splits(
    split_path: Path = SPLIT_PATH,
) -> dict[str, np.ndarray]:
    """Return checked zero-based indices, preserving official order."""

    source = loadmat(split_path)
    splits = {}

    for name, field, expected_count in (
        ("development", "trainNdxs", 795),
        ("test", "testNdxs", 654),
    ):
        matlab_ids = np.asarray(source[field]).reshape(-1)

        if matlab_ids.size != expected_count:
            raise ValueError(f"Unexpected number of {name} indices.")

        if not (
            np.isfinite(matlab_ids).all()
            and np.equal(matlab_ids, np.floor(matlab_ids)).all()
            and ((matlab_ids >= 1) & (matlab_ids <= SAMPLE_COUNT)).all()
        ):
            raise ValueError(f"Invalid MATLAB indices in {name} split.")

        python_ids = matlab_ids.astype(np.int64) - 1

        if np.unique(python_ids).size != expected_count:
            raise ValueError(f"Duplicate indices in {name} split.")

        splits[name] = python_ids

    development = splits["development"]
    test = splits["test"]

    if np.intersect1d(development, test).size != 0:
        raise ValueError("Development and test splits overlap.")

    if not np.array_equal(
        np.union1d(development, test),
        np.arange(SAMPLE_COUNT),
    ):
        raise ValueError("Splits do not cover all 1449 samples.")

    return splits


def read_nyu_sample(
    dataset: h5py.File,
    python_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one RGB image and its filled metric-depth ground truth."""

    if isinstance(python_index, (bool, np.bool_)):
        raise TypeError("Sample index must be an integer, not a boolean.")

    index = operator.index(python_index)

    if not 0 <= index < SAMPLE_COUNT:
        raise IndexError(f"Sample index is out of range: {index}")

    images = dataset["images"]
    depths = dataset["depths"]

    if images.shape != (1449, 3, 640, 480):
        raise ValueError(f"Unexpected images storage shape: {images.shape}")

    if depths.shape != (1449, 640, 480):
        raise ValueError(f"Unexpected depths storage shape: {depths.shape}")

    if images.dtype != np.dtype("uint8"):
        raise TypeError(f"Unexpected RGB dtype: {images.dtype}")

    if depths.dtype != np.dtype("float32"):
        raise TypeError(f"Unexpected depth dtype: {depths.dtype}")

    rgb = np.ascontiguousarray(images[index].transpose(2, 1, 0))
    depth_m = np.ascontiguousarray(depths[index].T)

    return rgb, depth_m