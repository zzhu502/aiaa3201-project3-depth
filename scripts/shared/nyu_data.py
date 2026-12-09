"""Shared NYU split and sample loading.

This module does not load models or write files.
Callers manage the HDF5 file lifetime and choose which split to use.
"""

import operator
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


from scripts.shared.files import ROOT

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


def read_rgb(dataset: h5py.File, index: int) -> np.ndarray:
    """Read only the RGB field. The stored channel order is C, W, H."""
    if isinstance(index, (bool, np.bool_)) or not 0 <= operator.index(index) < SAMPLE_COUNT:
        raise ValueError(f"Invalid NYU sample index: {index}")
    images = dataset["images"]
    if images.shape != (1449, 3, 640, 480) or images.dtype != np.uint8:
        raise ValueError("Unexpected NYU RGB storage layout")
    return np.ascontiguousarray(images[index].transpose(2, 1, 0))


def read_depth(dataset: h5py.File, index: int) -> np.ndarray:
    """Scoring only. Return the filled ground truth in metres."""
    depths = dataset["depths"]
    if depths.shape != (1449, 640, 480) or depths.dtype != np.float32:
        raise ValueError("Unexpected NYU depth storage layout")
    return np.ascontiguousarray(depths[index].T)
