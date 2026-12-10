"""Inspect the first NYU development sample without model inference."""

from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
from scipy.io import loadmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "nyuv2"
OUT = ROOT / "outputs" / "nyu" / "data_check"


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUT}"
        )

    split_path = DATA_DIR / "splits.mat"
    data_path = DATA_DIR / "nyu_depth_v2_labeled.mat"

    split = loadmat(split_path)
    matlab_ids = np.asarray(split["trainNdxs"]).reshape(-1)

    if matlab_ids.size != 795:
        raise ValueError("Expected 795 development indices")

    if not (
        np.isfinite(matlab_ids).all()
        and np.equal(matlab_ids, np.floor(matlab_ids)).all()
        and ((matlab_ids >= 1) & (matlab_ids <= 1449)).all()
    ):
        raise ValueError("Invalid development indices")

    sample_id = int(matlab_ids[0]) - 1

    with h5py.File(data_path, "r") as f:
        if f["images"].shape != (1449, 3, 640, 480):
            raise ValueError("Unexpected images storage shape")
        if f["depths"].shape != (1449, 640, 480):
            raise ValueError("Unexpected depths storage shape")

        rgb = f["images"][sample_id].transpose(2, 1, 0)
        gt = f["depths"][sample_id].T

    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Unexpected RGB shape or dtype")

    if gt.shape != (480, 640) or not np.issubdtype(
        gt.dtype, np.floating
    ):
        raise ValueError("Unexpected depth shape or dtype")

    valid = np.isfinite(gt) & (gt > 0)
    if not valid.any():
        raise ValueError("No finite positive reference depth")

    # Display settings only: do not modify the original depth array.
    display_min = 0.0
    display_max = float(np.ceil(gt[valid].max()))
    depth_view = np.ma.masked_where(~valid, gt)

    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("lightgray")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    axes[0].imshow(
        rgb, origin="upper", interpolation="nearest"
    )
    axes[0].set_title("RGB")

    depth_image = axes[1].imshow(
        depth_view,
        cmap=cmap,
        vmin=display_min,
        vmax=display_max,
        origin="upper",
        interpolation="nearest",
    )
    axes[1].set_title("Filled reference depth")

    axes[2].imshow(
        rgb, origin="upper", interpolation="nearest"
    )
    axes[2].imshow(
        depth_view,
        cmap=cmap,
        vmin=display_min,
        vmax=display_max,
        alpha=0.35,
        origin="upper",
        interpolation="nearest",
    )
    axes[2].set_title("RGB + reference depth overlay")

    for ax in axes:
        ax.set_xlabel("x (pixels)")
    axes[0].set_ylabel("y (pixels)")

    fig.colorbar(
        depth_image,
        ax=axes[1:].tolist(),
        label="Reference depth (m)",
        shrink=0.85,
    )

    fig.suptitle(
        "NYU development sample — reference data only\n"
        f"Python index: {sample_id} | MATLAB index: {sample_id + 1}"
    )

    info = {
        "purpose": "visual_check_of_one_development_sample",
        "paths_relative_to": "project root",
        "data_file": data_path.relative_to(ROOT).as_posix(),
        "split_file": split_path.relative_to(ROOT).as_posix(),
        "split_file_sha256": hashlib.sha256(
            split_path.read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "split": "development",
        "selection": "first entry in trainNdxs",
        "python_index": sample_id,
        "matlab_index": sample_id + 1,
        "depth_field": "depths",
        "depth_unit": "m",
        "rgb_shape": list(rgb.shape),
        "depth_shape": list(gt.shape),
        "rgb_dtype": str(rgb.dtype),
        "depth_dtype": str(gt.dtype),
        "rgb_array_sha256": hashlib.sha256(
            rgb.tobytes(order="C")
        ).hexdigest(),
        "depth_array_sha256": hashlib.sha256(
            gt.tobytes(order="C")
        ).hexdigest(),
        "finite_positive_depth_pixels": int(valid.sum()),
        "depth_min_m": float(gt[valid].min()),
        "depth_median_m": float(np.median(gt[valid])),
        "depth_max_m": float(gt[valid].max()),
        "display_range_m": [display_min, display_max],
        "overlay_alpha": 0.35,
        "figure": "sample_preview.png",
    }

    OUT.mkdir(parents=True, exist_ok=False)
    try:
        fig.savefig(OUT / "sample_preview.png", dpi=150)
    finally:
        plt.close(fig)

    (OUT / "sample_info.json").write_text(
        json.dumps(info, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("Split: development")
    print(f"Python index: {sample_id} | MATLAB index: {sample_id + 1}")
    print(f"RGB shape: {rgb.shape} | Depth shape: {gt.shape}")
    print(f"Display range: {display_min:.1f} to {display_max:.1f} m")
    print("Saved: sample_preview.png")
    print("Saved: sample_info.json")
    print(f"Saved to: {OUT}")


if __name__ == "__main__":
    main()