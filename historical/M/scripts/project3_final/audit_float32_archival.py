"""Read-only precision audit for float64 -> float32 archival of spatial predictions.

Computes:
  1. Exact GT-free numerical differences and analytical upper bounds on the 654
     sealed test spatial predictions (reading ONLY predictions and already-sealed
     per_image_metrics.csv; ZERO test GT or test RGB slices read).
  2. Supporting empirical float64-vs-float32 metric differences (AbsRel, RMSE,
     and exact delta1 flip count) across all 795 development out-of-fold M
     predictions (using ONLY development GT slices).
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import TEST, read_json, sha256_file
from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits
from nyu_metrics import EVAL_CROP, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth


DEFAULT_OUT = ROOT / "outputs/project3_m_final_20261203/float32_archival_audit.json"
BC_ROOT = ROOT / "direction_bc_integration"


def compute_test_gt_free_bounds(test_dir: Path) -> dict:
    """Compute exact pixel diffs and GT-free RMSE/AbsRel bounds on the 654 test array."""
    completion = read_json(test_dir / "completion.json")
    npy_path = test_dir / "spatial_residual_prediction.npy"
    csv_path = test_dir / "per_image_metrics.csv"
    fp64_sha = sha256_file(npy_path)
    csv_sha = sha256_file(csv_path)
    assert fp64_sha == completion["artifacts_sha256"]["spatial_residual_prediction.npy"]
    assert csv_sha == completion["artifacts_sha256"]["per_image_metrics.csv"]

    arr64 = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    assert arr64.shape == (654, 480, 640) and arr64.dtype == np.float64

    with csv_path.open(encoding="utf-8", newline="") as stream:
        sp_rows = [r for r in csv.DictReader(stream) if r["method"] == "spatial_residual"]
    assert len(sp_rows) == 654

    max_abs_all = 0.0
    max_abs_clip = 0.0
    max_rel_all = 0.0
    rms_bounds = []
    absrel_bounds = []

    for i in range(654):
        assert int(sp_rows[i]["gt_valid_pixels"]) == int(sp_rows[i]["crop_pixels"]) == 238560
        p64 = np.asarray(arr64[i], dtype=np.float64)
        p32 = p64.astype(np.float32).astype(np.float64)
        diff = np.abs(p32 - p64)
        max_abs_all = max(max_abs_all, float(diff.max()))
        max_rel_all = max(max_rel_all, float((diff / p64).max()))

        c64 = np.clip(p64[EVAL_CROP], MIN_DEPTH_M, MAX_DEPTH_M)
        c32 = np.clip(p32[EVAL_CROP], MIN_DEPTH_M, MAX_DEPTH_M)
        dc = np.abs(c32 - c64)
        max_abs_clip = max(max_abs_clip, float(dc.max()))
        # Reverse triangle inequality: |RMSE(c32, g) - RMSE(c64, g)| <= RMS(c32 - c64).
        rms_bounds.append(float(np.sqrt(np.mean(dc ** 2))))
        # Since c64/g <= 1 + |c64 - g|/g, |AbsRel(c32) - AbsRel(c64)| <= eps_i * (1 + AbsRel(c64)).
        eps_i = float((dc / c64).max())
        absrel_bounds.append(eps_i * (1.0 + float(sp_rows[i]["abs_rel"])))

    return {
        "shape": list(arr64.shape),
        "original_dtype": "float64",
        "archived_dtype": "float32",
        "original_float64_sha256": fp64_sha,
        "sealed_per_image_csv_sha256": csv_sha,
        "max_abs_diff_all_pixels_m": max_abs_all,
        "max_abs_diff_clipped_crop_m": max_abs_clip,
        "max_rel_diff_all_pixels": max_rel_all,
        "mean_rmse_upper_bound_m": float(np.mean(rms_bounds)),
        "max_image_rmse_upper_bound_m": float(np.max(rms_bounds)),
        "mean_absrel_upper_bound": float(np.mean(absrel_bounds)),
        "max_image_absrel_upper_bound": float(np.max(absrel_bounds)),
        "delta1_test_flips": (
            "not_measured_to_preserve_zero_test_gt_access; "
            "supported empirically (not proved) by zero flips on 795 development images"
        ),
    }


def compute_dev_empirical_check(bc_root: Path) -> dict:
    """Empirical float64 vs float32 replay on all 795 development out-of-fold M maps (dev GT only)."""
    splits = load_nyu_splits()
    dev_set = {int(i) for i in splits["development"].tolist()}
    test_set = {int(i) for i in splits["test"].tolist()}
    assert len(dev_set) == 795 and len(test_set) == 654 and not (dev_set & test_set)

    deltas = {"abs_rel": [], "rmse_m": [], "delta1": []}
    max_abs = 0.0
    nonzero_delta1_images = 0
    seen = set()

    with h5py.File(DATA_PATH, "r") as ds:
        for fold in range(5):
            meta = read_json(bc_root / f"spatial/{fold}.json")
            bank = bc_root / f"round2/banks/full_{fold}"
            for idx in meta["held"]:
                i = int(idx)
                assert i in dev_set and i not in test_set
                seen.add(i)
                with np.load(bank / f"{i:06d}.npz", allow_pickle=False) as z:
                    m64 = np.asarray(z["M"], dtype=np.float64)
                m32 = m64.astype(np.float32).astype(np.float64)
                max_abs = max(max_abs, float(np.max(np.abs(m32 - m64))))
                gt = np.ascontiguousarray(ds["depths"][i].T)
                s64 = evaluate_nyu_depth(m64, gt)
                s32 = evaluate_nyu_depth(m32, gt)
                if s32["delta1"] != s64["delta1"]:
                    nonzero_delta1_images += 1
                for k in deltas:
                    deltas[k].append(s32[k] - s64[k])

    assert seen == dev_set
    return {
        "images": len(seen),
        "max_abs_diff_all_pixels_m": max_abs,
        "nonzero_delta1_flip_images": nonzero_delta1_images,
        "mean_metric_diff": {k: float(np.mean(v)) for k, v in deltas.items()},
        "max_abs_per_image_metric_diff": {k: float(np.max(np.abs(v))) for k, v in deltas.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--test-only", action="store_true", help="Skip 795-image dev empirical check.")
    args = parser.parse_args()

    out_path = args.output if args.output.is_absolute() else (ROOT / args.output)
    assert "torch" not in sys.modules

    test_bounds = compute_test_gt_free_bounds(TEST)
    dev_empirical = None if args.test_only else compute_dev_empirical_check(BC_ROOT)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generator_script": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "generator_script_sha256": sha256_file(Path(__file__).resolve()),
        "data_access_provenance": {
            "test_predictions_and_sealed_csv_read": True,
            "test_indices_read_for_exclusion_only": not args.test_only,
            "test_gt_or_rgb_slices_read": False,
            "dev_gt_slices_read_for_empirical_delta1_check": not args.test_only,
            "split_mat_sha256": sha256_file(SPLIT_PATH) if not args.test_only else None,
        },
        "test_654_gt_free_bounds": test_bounds,
        "dev_795_empirical_f32_minus_f64": dev_empirical,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
