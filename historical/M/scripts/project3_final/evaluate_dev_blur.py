"""Read-only CPU evaluation and CSV audit of NYU development background blur.

Supports two execution modes:
  1. `--mode audit-csv` (default): Pure-CPU verification requiring no datasets or
     archived prediction caches. Reads `reports/dev_blur_eval/per_image.csv`,
     recomputes all Table 6 summary statistics and 2,000-draw paired scene
     bootstrap intervals, and checks exact agreement with `summary.json`.
  2. `--mode archived-banks --execute`: Full pixel-level CPU re-rendering over
     the 795 official NYU development images (249 scenes, 5 scene-disjoint folds
     matching Table 3) from archived out-of-fold prediction banks in the full
     research workspace.

For full pixel-level re-rendering from scratch in a clean checkout (using only
official NYU data and pretrained weights), pass `--eval-blur` to:
  `python -B scripts/project3_final/reproduce.py develop --output-dir <dir> --eval-blur`

Strictly reuses the application renderer from render_nyu_background_blur.py
(sharp <= 2.0 m, smoothstep transition 2.0-2.5 m, Gaussian sigma=8 px, reflect
padding, truncate=3.0, uint8 rounding). Zero model training, zero GPU usage, and
zero reading of any test RGB or test ground-truth depth slices.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_unidepth_sample import sha256_file
from nyu_metrics import EVAL_CROP, IMAGE_SHAPE, MAX_DEPTH_M, MIN_DEPTH_M, evaluate_nyu_depth
from render_nyu_background_blur import (
    BLUR_SIGMA_PX,
    BLUR_TRUNCATE,
    SHARP_LIMIT_M,
    TRANSITION_M,
    blur_weight,
    composite,
    make_blurred_rgb,
)


DATA_SHA256 = "2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa"
SPLIT_SHA256 = "6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee"
ABLATION_CSV = ROOT / "reports/nyu_ablation/development/per_image_metrics.csv"
ABLATION_CSV_SHA256 = "fb04eb161e7546d0312502ad6ddf4906fa2369d591da9dcd420b1787f762e5a9"
DEV_BASELINE_DIR = ROOT / "outputs/nyu/unidepth_v2_vits14/development_baseline"
BC_ROOT = ROOT / "direction_bc_integration"
DEFAULT_OUT = ROOT / "outputs/project3_m_final_20261203/dev_blur_eval"
DEFAULT_AUDIT_DIR = ROOT / "reports/dev_blur_eval"

METHODS = ("raw", "global_B", "camera_scale", "spatial_075")
METRIC_SUFFIXES = ("mae_dn", "ge8_pixel_frac", "ge8_channel_frac", "changed_pixel_frac_vs_gt", "alpha_mae")
ABLATION_KEY = {
    "global_B": "global_B",
    "camera_scale": "camera",
    "spatial_075": "camera_mlp_075",
}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261203
GE_DN_THRESHOLD = 8


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict]):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def evaluate_single_image_blur(
    rgb: np.ndarray,
    gt64: np.ndarray,
    depths: dict[str, np.ndarray],
    *,
    index: int,
    fold: int,
    scene: str,
    strict_b_scale: float,
    camera_scale: float,
    expected_valid_pixels: int | None = None,
) -> dict:
    """Render and score all four blur composites against filled-GT blur on one image."""
    blurred = make_blurred_rgb(rgb)
    w_gt = blur_weight(gt64)
    img_gt = composite(rgb, blurred, w_gt)

    gt_crop = gt64[EVAL_CROP]
    valid = np.isfinite(gt_crop) & (gt_crop > MIN_DEPTH_M) & (gt_crop < MAX_DEPTH_M)
    valid_count = int(np.count_nonzero(valid))
    if expected_valid_pixels is not None:
        assert valid_count == expected_valid_pixels, (index, valid_count, expected_valid_pixels)

    gt_img_valid = img_gt[EVAL_CROP][valid].astype(np.float64)
    w_gt_valid = w_gt[EVAL_CROP][valid]

    row_record = {
        "python_index": int(index),
        "fold": int(fold),
        "scene": scene,
        "gt_valid_pixels": valid_count,
        "gt_nonzero_blur_frac": float(np.mean(w_gt_valid > 0.0)),
        "gt_full_blur_frac": float(np.mean(w_gt_valid == 1.0)),
        "strict_b_scale": float(strict_b_scale),
        "camera_scale": float(camera_scale),
    }

    rendered_imgs = {}
    for method_name in METHODS:
        w_m = blur_weight(depths[method_name])
        img_m = composite(rgb, blurred, w_m)
        rendered_imgs[method_name] = img_m

        abs_diff = np.abs(img_m[EVAL_CROP][valid].astype(np.float64) - gt_img_valid)
        max_ch_diff = abs_diff.max(axis=1)

        row_record[f"{method_name}_mae_dn"] = float(abs_diff.mean())
        row_record[f"{method_name}_ge8_pixel_frac"] = float(np.mean(max_ch_diff >= GE_DN_THRESHOLD))
        row_record[f"{method_name}_ge8_channel_frac"] = float(np.mean(abs_diff >= GE_DN_THRESHOLD))
        row_record[f"{method_name}_changed_pixel_frac_vs_gt"] = float(np.mean(max_ch_diff >= 1.0))
        row_record[f"{method_name}_alpha_mae"] = float(np.mean(np.abs(w_m[EVAL_CROP][valid] - w_gt_valid)))

    raw_vs_sp_full = np.any(rendered_imgs["raw"] != rendered_imgs["spatial_075"], axis=2)
    raw_vs_sp_crop = raw_vs_sp_full[EVAL_CROP][valid]
    row_record["spatial_vs_raw_changed_pixel_frac_full"] = float(raw_vs_sp_full.mean())
    row_record["spatial_vs_raw_changed_pixel_frac_valid"] = float(raw_vs_sp_crop.mean())
    return row_record


def scene_bootstrap_mean(values: np.ndarray, scene_ids: np.ndarray, draw: np.ndarray) -> dict:
    """Compute image-equal mean and percentile 95% CI from pre-drawn scene counts."""
    v = np.asarray(values, dtype=np.float64)
    den = draw @ np.bincount(scene_ids)
    num = draw @ np.bincount(scene_ids, weights=v)
    boot = num[den > 0] / den[den > 0]
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.quantile(v, 0.95)),
        "std": float(np.std(v, ddof=0)),
        "ci95_mean": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    }


def summarize_paired_diff(
    treatment: np.ndarray,
    reference: np.ndarray,
    scene_ids: np.ndarray,
    folds: np.ndarray,
    draw: np.ndarray,
) -> dict:
    diff = np.asarray(treatment, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    stats = scene_bootstrap_mean(diff, scene_ids, draw)
    ref_mean = float(np.mean(reference))
    rel_red = float(-stats["mean"] / ref_mean) if ref_mean > 0 else None
    return {
        "mean_diff": stats["mean"],
        "median_diff": stats["median"],
        "p95_diff": stats["p95"],
        "ci95_mean_diff": stats["ci95_mean"],
        "relative_reduction": rel_red,
        "improved": int(np.sum(diff < 0.0)),
        "worse": int(np.sum(diff > 0.0)),
        "tied": int(np.sum(diff == 0.0)),
        "fold_mean_diffs": [float(diff[folds == k].mean()) for k in range(5)],
    }


def aggregate_blur_rows(per_image_rows: list[dict]) -> dict:
    """Aggregate per-image blur rows with 2,000 paired scene-bootstrap replicates."""
    scene_names = [r["scene"] for r in per_image_rows]
    unique_scenes, scene_ids = np.unique(scene_names, return_inverse=True)
    n_scenes = len(unique_scenes)
    assert n_scenes == 249 and len(per_image_rows) == 795, (len(per_image_rows), n_scenes)

    folds_arr = np.array([int(r["fold"]) for r in per_image_rows], dtype=np.int64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = rng.multinomial(n_scenes, np.full(n_scenes, 1.0 / n_scenes), BOOTSTRAP_REPLICATES)

    def col(key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in per_image_rows], dtype=np.float64)

    method_summaries = {
        method_name: {
            suffix: scene_bootstrap_mean(col(f"{method_name}_{suffix}"), scene_ids, draw)
            for suffix in METRIC_SUFFIXES
        }
        for method_name in METHODS
    }

    pairs = (
        ("spatial_075", "raw"),
        ("spatial_075", "global_B"),
        ("spatial_075", "camera_scale"),
        ("camera_scale", "global_B"),
        ("global_B", "raw"),
    )
    paired_comparisons = {
        f"{treat}_minus_{ref}": {
            suffix: summarize_paired_diff(
                col(f"{treat}_{suffix}"), col(f"{ref}_{suffix}"), scene_ids, folds_arr, draw
            )
            for suffix in METRIC_SUFFIXES
        }
        for treat, ref in pairs
    }

    sp_vs_raw_mae = paired_comparisons["spatial_075_minus_raw"]["mae_dn"]
    sp_vs_b_mae = paired_comparisons["spatial_075_minus_global_B"]["mae_dn"]
    sp_vs_cam_mae = paired_comparisons["spatial_075_minus_camera_scale"]["mae_dn"]

    hypothesis_check = {
        "spatial_beats_raw_mae_dn_ci95_strictly_negative": bool(sp_vs_raw_mae["ci95_mean_diff"][1] < 0.0),
        "spatial_beats_global_B_mae_dn_ci95_strictly_negative": bool(sp_vs_b_mae["ci95_mean_diff"][1] < 0.0),
        "spatial_beats_camera_mae_dn_ci95_strictly_negative": bool(sp_vs_cam_mae["ci95_mean_diff"][1] < 0.0),
        "all_three_supported": bool(
            sp_vs_raw_mae["ci95_mean_diff"][1] < 0.0
            and sp_vs_b_mae["ci95_mean_diff"][1] < 0.0
            and sp_vs_cam_mae["ci95_mean_diff"][1] < 0.0
        ),
    }

    gt_blur_context = {
        "images_with_any_gt_blur": int(np.sum(col("gt_nonzero_blur_frac") > 0.0)),
        "mean_gt_nonzero_blur_frac": float(col("gt_nonzero_blur_frac").mean()),
        "mean_gt_full_blur_frac": float(col("gt_full_blur_frac").mean()),
        "mean_spatial_vs_raw_changed_pixel_frac_full": float(col("spatial_vs_raw_changed_pixel_frac_full").mean()),
        "mean_spatial_vs_raw_changed_pixel_frac_valid": float(col("spatial_vs_raw_changed_pixel_frac_valid").mean()),
    }

    return {
        "images": len(per_image_rows),
        "scenes": n_scenes,
        "folds": 5,
        "gt_blur_context": gt_blur_context,
        "methods": method_summaries,
        "paired_comparisons": paired_comparisons,
        "hypothesis_check": hypothesis_check,
    }


def print_summary(agg: dict, header: str):
    print(f"\n=== {header} ({agg['images']} images, {agg['scenes']} scenes) ===")
    for m in METHODS:
        s_mae = agg["methods"][m]["mae_dn"]
        s_ge8 = agg["methods"][m]["ge8_pixel_frac"]
        print(
            f"{m:14s} | MAE(DN): mean={s_mae['mean']:.4f} med={s_mae['median']:.4f} p95={s_mae['p95']:.4f} "
            f"| >=8DN px%: mean={100*s_ge8['mean']:.2f}% med={100*s_ge8['median']:.2f}% p95={100*s_ge8['p95']:.2f}%"
        )
    print("\n--- Paired differences (Spatial 0.75 minus Reference) ---")
    for ref in ("raw", "global_B", "camera_scale"):
        c_mae = agg["paired_comparisons"][f"spatial_075_minus_{ref}"]["mae_dn"]
        c_ge8 = agg["paired_comparisons"][f"spatial_075_minus_{ref}"]["ge8_pixel_frac"]
        print(
            f"vs {ref:12s} | dMAE={c_mae['mean_diff']:+.4f} DN "
            f"95%CI=[{c_mae['ci95_mean_diff'][0]:+.4f}, {c_mae['ci95_mean_diff'][1]:+.4f}] "
            f"(rel {100*c_mae['relative_reduction']:+.2f}%, imp/wrs/tie={c_mae['improved']}/{c_mae['worse']}/{c_mae['tied']}) "
            f"| d>=8DN={100*c_ge8['mean_diff']:+.2f}pp "
            f"95%CI=[{100*c_ge8['ci95_mean_diff'][0]:+.2f}, {100*c_ge8['ci95_mean_diff'][1]:+.2f}]pp"
        )
    print("Hypothesis check:", agg["hypothesis_check"])


def assert_nested_close(actual, expected, path="root", tol=1e-12):
    if isinstance(expected, dict):
        for k, v in expected.items():
            assert k in actual, f"Missing key {path}.{k}"
            assert_nested_close(actual[k], v, f"{path}.{k}", tol)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"Length mismatch at {path}"
        for idx, (a, b) in enumerate(zip(actual, expected)):
            assert_nested_close(a, b, f"{path}[{idx}]", tol)
    elif isinstance(expected, bool):
        assert actual is expected, f"Bool mismatch at {path}: {actual} vs {expected}"
    elif isinstance(expected, (int, float)):
        assert abs(float(actual) - float(expected)) <= tol, f"Value mismatch at {path}: {actual} vs {expected}"
    else:
        assert actual == expected, f"Mismatch at {path}: {actual} vs {expected}"


def run_audit_csv(csv_dir: Path):
    assert "torch" not in sys.modules, "CSV audit must run on pure CPU without torch."
    csv_path = csv_dir / "per_image.csv"
    summary_path = csv_dir / "summary.json"
    completion_path = csv_dir / "completion.json"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing per_image.csv for audit: {csv_path}")
    if completion_path.is_file():
        comp = read_json(completion_path)
        for fn, expected_sha in comp.get("artifacts_sha256", {}).items():
            assert sha256_file(csv_dir / fn) == expected_sha, f"Digest mismatch for {csv_dir / fn}"

    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 795 and len({int(r["python_index"]) for r in rows}) == 795
    # Verify fold scene isolation directly from the CSV rows.
    fold_scenes = {k: set() for k in range(5)}
    for r in rows:
        fold_scenes[int(r["fold"])].add(r["scene"])
    for a in range(5):
        for b in range(a + 1, 5):
            assert not (fold_scenes[a] & fold_scenes[b]), f"Scene overlap between folds {a} and {b}."

    agg = aggregate_blur_rows(rows)
    if summary_path.is_file():
        recorded = read_json(summary_path)
        assert recorded["per_image_csv_sha256"] == sha256_file(csv_path)
        for section in ("gt_blur_context", "methods", "paired_comparisons", "hypothesis_check"):
            assert_nested_close(agg[section], recorded[section], section, tol=1e-12)
        print(f"Verified exact Table 6 agreement (<=1e-12) against {summary_path}")

    print_summary(agg, "WP1 CSV Audit of Out-of-Fold Background Blur")


def run_archived_banks(out_dir: Path, banks_root: Path, execute: bool):
    if not execute:
        print(f"Read-only check mode. Pass --mode archived-banks --execute to evaluate 795 dev images into {out_dir}")
        return
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    assert "torch" not in sys.modules, "CPU-only evaluation must not import torch."
    import h5py
    from nyu_data import DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample
    from run_nyu_calibration import read_strings

    started = time.perf_counter()

    # 1. Verify pinned NYU container, official split, and archived development CSV digests.
    data_sha = sha256_file(DATA_PATH)
    split_sha = sha256_file(SPLIT_PATH)
    ablation_sha = sha256_file(ABLATION_CSV)
    dev_csv_path = DEV_BASELINE_DIR / "per_image_metrics.csv"
    dev_csv_sha = sha256_file(dev_csv_path)

    assert data_sha == DATA_SHA256, f"NYU data SHA-256 mismatch: {data_sha}"
    assert split_sha == SPLIT_SHA256, f"NYU split SHA-256 mismatch: {split_sha}"
    assert ablation_sha == ABLATION_CSV_SHA256, f"Ablation CSV SHA-256 mismatch: {ablation_sha}"

    splits = load_nyu_splits()
    dev_indices = [int(i) for i in splits["development"].tolist()]
    dev_set = set(dev_indices)
    test_set = {int(i) for i in splits["test"].tolist()}
    assert len(dev_set) == 795 and len(test_set) == 654 and not (dev_set & test_set)

    with dev_csv_path.open(encoding="utf-8", newline="") as stream:
        dev_baseline_rows = {int(r["python_index"]): r for r in csv.DictReader(stream)}
    assert set(dev_baseline_rows) == dev_set

    with ABLATION_CSV.open(encoding="utf-8", newline="") as stream:
        ablation_rows = {
            (int(r["python_index"]), r["method"]): r
            for r in csv.DictReader(stream)
            if r["method"] in ABLATION_KEY.values()
        }
    assert len(ablation_rows) == len(dev_set) * len(ABLATION_KEY)

    # 2. Verify fold definitions and SHA-256 digests for all 5 scene-disjoint development folds.
    fold_records = {}
    held_plan = []
    seen_held = set()

    for fold in range(5):
        meta_path = banks_root / f"spatial/{fold}.json"
        field_path = banks_root / f"spatial/{fold}.npz"
        weight_path = banks_root / f"spatial/{fold}.pt"
        bank_dir = banks_root / f"round2/banks/full_{fold}"
        bank_inputs_path = bank_dir / "inputs.json"
        bank_complete_path = bank_dir / "complete.json"

        meta = read_json(meta_path)
        bank_inputs = read_json(bank_inputs_path)
        bank_complete = read_json(bank_complete_path)

        field_sha = sha256_file(field_path)
        weight_sha = sha256_file(weight_path)
        inputs_sha = sha256_file(bank_inputs_path)

        assert field_sha == meta["field_sha"] == bank_inputs["field"], f"Fold {fold} field hash mismatch."
        assert weight_sha == meta["weight_sha"], f"Fold {fold} weight hash mismatch."
        assert inputs_sha == bank_complete["inputs_sha"], f"Fold {fold} bank inputs hash mismatch."

        fit_ids = [int(i) for i in meta["fit"]]
        held_ids = [int(i) for i in meta["held"]]
        assert fit_ids == bank_inputs["fit"] and held_ids == bank_inputs["held"]
        assert len(fit_ids) == 636 and len(held_ids) == 159
        assert set(fit_ids).issubset(dev_set) and set(held_ids).issubset(dev_set)
        assert not (set(fit_ids) & test_set) and not (set(held_ids) & test_set)
        assert not (set(fit_ids) & set(held_ids))
        assert not (seen_held & set(held_ids))
        seen_held.update(held_ids)

        with np.load(field_path, allow_pickle=False) as field_npz:
            assert [int(i) for i in field_npz["indices"].tolist()] == held_ids
            cam_scales = field_npz["scale"].reshape(-1).astype(np.float64).tolist()
        assert len(cam_scales) == len(held_ids)

        strict_b_scale = float(meta["scalar"])
        assert np.isfinite(strict_b_scale) and strict_b_scale > 0.0

        fold_records[str(fold)] = {
            "fit_count": len(fit_ids),
            "held_count": len(held_ids),
            "strict_b_scale": strict_b_scale,
            "field_npz_sha256": field_sha,
            "weight_pt_sha256": weight_sha,
            "bank_inputs_sha256": inputs_sha,
            "bank_complete_sha256": sha256_file(bank_complete_path),
            "max_abs_archive_score_difference": meta["max_abs_archive_score_difference"],
        }
        for idx, cam_scale in zip(held_ids, cam_scales):
            held_plan.append((idx, fold, strict_b_scale, float(cam_scale), bank_dir / f"{idx:06d}.npz"))

    assert seen_held == dev_set and len(held_plan) == 795
    held_plan.sort(key=lambda item: item[0])
    assert [item[0] for item in held_plan] == dev_indices

    # 3. Iterate over the 795 official development images ONLY (zero test RGB/GT slice reads).
    per_image_rows = []
    max_metric_check_diff = {m: 0.0 for m in METHODS}

    with h5py.File(DATA_PATH, "r") as dataset:
        scenes = read_strings(dataset, "scenes")
        for fold in range(5):
            meta = read_json(banks_root / f"spatial/{fold}.json")
            fit_scenes = {scenes[int(i)] for i in meta["fit"]}
            held_scenes = {scenes[int(i)] for i in meta["held"]}
            assert not (fit_scenes & held_scenes), f"Scene leakage detected in fold {fold}."

        for pos, (index, fold, b_scale, cam_scale, bank_npz_path) in enumerate(held_plan):
            assert index in dev_set and index not in test_set
            base_row = dev_baseline_rows[index]
            scene = scenes[index]

            rgb, gt = read_nyu_sample(dataset, index)
            assert array_sha256(rgb) == base_row["rgb_array_sha256"], f"RGB hash mismatch: {index}"
            assert array_sha256(gt) == base_row["gt_array_sha256"], f"GT hash mismatch: {index}"

            raw_payload = (DEV_BASELINE_DIR / base_row["prediction_file"]).read_bytes()
            assert hashlib.sha256(raw_payload).hexdigest() == base_row["prediction_sha256"], f"Raw hash mismatch: {index}"
            raw = np.load(io.BytesIO(raw_payload), allow_pickle=False)
            assert raw.shape == IMAGE_SHAPE and raw.dtype == np.float32

            with np.load(bank_npz_path, allow_pickle=False) as bank_item:
                spatial_m = np.asarray(bank_item["M"], dtype=np.float64)
            assert spatial_m.shape == IMAGE_SHAPE and np.isfinite(spatial_m).all() and (spatial_m > 0).all()

            raw64 = raw.astype(np.float64)
            depths = {
                "raw": raw64,
                "global_B": raw64 * b_scale,
                "camera_scale": raw64 * cam_scale,
                "spatial_075": spatial_m,
            }

            gt64 = gt.astype(np.float64)
            for method_name, depth_arr in depths.items():
                scored = evaluate_nyu_depth(depth_arr, gt64)
                if method_name == "raw":
                    ref_row = base_row
                else:
                    ref_row = ablation_rows[(index, ABLATION_KEY[method_name])]
                    assert int(ref_row["fold"]) == fold
                for metric_key in ("abs_rel", "rmse_m", "delta1"):
                    err = abs(scored[metric_key] - float(ref_row[metric_key]))
                    if err > max_metric_check_diff[method_name]:
                        max_metric_check_diff[method_name] = err
                    tol = 1e-5 if metric_key == "delta1" else 2e-7
                    assert err < tol, (index, method_name, metric_key, err)

            row_record = evaluate_single_image_blur(
                rgb,
                gt64,
                depths,
                index=index,
                fold=fold,
                scene=scene,
                strict_b_scale=b_scale,
                camera_scale=cam_scale,
                expected_valid_pixels=int(base_row["gt_valid_pixels"]),
            )
            per_image_rows.append(row_record)
            if (pos + 1) % 100 == 0 or (pos + 1) == len(held_plan):
                print(f"Evaluated {pos + 1}/{len(held_plan)} development images (pure CPU).", flush=True)

    assert "torch" not in sys.modules, "torch unexpectedly imported during CPU evaluation."

    agg = aggregate_blur_rows(per_image_rows)

    out_dir.mkdir(parents=True, exist_ok=False)
    csv_path = out_dir / "per_image.csv"
    write_csv(csv_path, per_image_rows)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Read-only CPU out-of-fold application evaluation on all 795 official NYU development "
            "images (249 scenes, 5 scene-disjoint folds matching Table 3). Zero training and zero "
            "reading of test RGB or test ground-truth depth slices."
        ),
        "images": agg["images"],
        "scenes": agg["scenes"],
        "folds": agg["folds"],
        "data_access_provenance": {
            "test_indices_read_for_exclusion_only": True,
            "full_mat_container_hashed_for_integrity": True,
            "test_gt_or_rgb_slices_read": False,
            "gpu_or_torch_used": False,
            "note": (
                "splits.mat testNdxs is loaded solely to verify zero overlap with development indices; "
                "nyu_depth_v2_labeled.mat is hashed as an opaque byte stream for integrity; every HDF5 "
                "RGB/depth slice read is asserted to belong to development and not test."
            ),
        },
        "renderer_parameters": {
            "sharp_limit_m": SHARP_LIMIT_M,
            "transition_width_m": TRANSITION_M,
            "gaussian_sigma_px": BLUR_SIGMA_PX,
            "gaussian_truncate": BLUR_TRUNCATE,
            "gaussian_boundary_mode": "reflect",
            "blur_weight_formula": "t*t*(3-2*t), t=clip((depth-2.0)/0.5, 0, 1)",
            "uint8_rounding": "np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)",
        },
        "evaluation_mask": {
            "crop_yx": [EVAL_CROP[0].start, EVAL_CROP[0].stop, EVAL_CROP[1].start, EVAL_CROP[1].stop],
            "gt_depth_m_exclusive": [MIN_DEPTH_M, MAX_DEPTH_M],
            "ge_dn_threshold": GE_DN_THRESHOLD,
            "ge8_pixel_frac_definition": "Fraction of valid crop pixels with max_c |I_pred(x,c) - I_gt(x,c)| >= 8 DN.",
            "ge8_channel_frac_definition": "Fraction of valid crop pixel-channels with |I_pred(x,c) - I_gt(x,c)| >= 8 DN.",
            "mae_dn_definition": "Mean |I_pred(x,c) - I_gt(x,c)| in 0-255 uint8 DN across valid crop pixels and 3 RGB channels.",
        },
        "bootstrap": {
            "unit": "paired complete scenes with replacement",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "weighting": "equal per image within each bootstrap draw",
        },
        "gt_blur_context": agg["gt_blur_context"],
        "methods": agg["methods"],
        "paired_comparisons": agg["paired_comparisons"],
        "hypothesis_check": agg["hypothesis_check"],
        "limitations": (
            "Evaluated against filled NYU Depth V2 ground-truth depth composites, which inherit "
            "depth-inpainting ambiguity near boundaries and do not constitute human perceptual "
            "quality ratings. The preblurred composite is a fixed-threshold demonstration rather "
            "than physical lens defocus."
        ),
        "max_archive_nyu_metric_diff": max_metric_check_diff,
        "input_sha256": {
            "data/raw/nyuv2/nyu_depth_v2_labeled.mat": data_sha,
            "data/raw/nyuv2/splits.mat": split_sha,
            "reports/nyu_ablation/development/per_image_metrics.csv": ablation_sha,
            "outputs/nyu/unidepth_v2_vits14/development_baseline/per_image_metrics.csv": dev_csv_sha,
            "script": sha256_file(Path(__file__).resolve()),
        },
        "fold_records": fold_records,
        "per_image_csv_sha256": sha256_file(csv_path),
        "wall_seconds": time.perf_counter() - started,
    }
    summary_path = out_dir / "summary.json"
    write_json(summary_path, summary)
    write_json(out_dir / "completion.json", {
        "status": "complete",
        "artifacts_sha256": {
            csv_path.name: sha256_file(csv_path),
            summary_path.name: sha256_file(summary_path),
        },
    })

    print_summary(agg, "WP1 Dev Out-of-Fold Background Blur Summary")
    print(f"Saved outputs to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("audit-csv", "archived-banks"),
        default="audit-csv",
        help="audit-csv: zero-data CSV verification of Table 6 (default); archived-banks: full pixel re-render.",
    )
    parser.add_argument("--csv-dir", type=Path, default=DEFAULT_AUDIT_DIR, help="Directory holding per_image.csv/summary.json for audit-csv.")
    parser.add_argument("--execute", action="store_true", help="Required with --mode archived-banks to write outputs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT, help="Destination directory for archived-banks mode.")
    parser.add_argument("--banks-root", type=Path, default=BC_ROOT, help="Directory holding spatial/ and round2/banks/ for archived-banks mode.")
    args = parser.parse_args()

    if args.mode == "audit-csv":
        csv_dir = args.csv_dir if args.csv_dir.is_absolute() else (ROOT / args.csv_dir)
        run_audit_csv(csv_dir)
    else:
        out_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
        banks_root = args.banks_root if args.banks_root.is_absolute() else (ROOT / args.banks_root)
        run_archived_banks(out_dir, banks_root, args.execute)


if __name__ == "__main__":
    main()
