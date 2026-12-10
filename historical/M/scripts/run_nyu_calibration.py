"""CPU development cross-validation for global NYU scale calibration.

Without --execute, no data libraries are imported and no files are written.
This entry does not fit the final all-development scale or evaluate test images.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches
import time


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/nyu/unidepth_v2_vits14/development_baseline"
OUT = ROOT / "outputs/nyu/unidepth_v2_vits14/calibration_cv"

FOLD_HASHES = (
    "bebfd5f986c70b5e7e00f71b3bf0568a1c2c19e4a6a901531f71839538af58b1",
    "fe26a6fabc5ef5868998aa7d61973dde185f4d8b864f4da9ff7cf4ad61d4413c",
    "97f2ec9483e88c5376dab1816a70195db345be22081db47a9a3f6d61acc90d7e",
    "31c5f5f92ef7e4d532db33cbc7aaa8da47bcc24d1537312689e7447416e63a27",
    "fe96251a7cb030a740cbfcac6feeac0bba60a7bded3fdbba6a45bb3ee0231e09",
)
METRIC_KEYS = ("abs_rel", "rmse_m", "delta1")
COUNT_KEYS = (
    "gt_valid_pixels", "crop_pixels",
    "clipped_low_pixels", "clipped_high_pixels",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def index_hash(indices):
    import numpy as np

    return hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes()
    ).hexdigest()


def read_strings(dataset, name):
    values = [
        "".join(chr(int(c)) for c in dataset[ref][()].reshape(-1))
        for ref in dataset[name][()].reshape(-1)
    ]
    require(len(values) == 1449 and all(values), f"Invalid {name}.")
    return values


def make_folds(indices, scenes):
    import numpy as np

    by_scene = {}
    for index in indices:
        by_scene.setdefault(scenes[index], []).append(index)
    require(len(by_scene) == 249, "Expected 249 development scenes.")

    order = sorted(by_scene)
    rng = np.random.Generator(np.random.PCG64(42))
    order = [order[int(i)] for i in rng.permutation(len(order))]
    order.sort(key=lambda scene: -len(by_scene[scene]))

    groups = [set() for _ in range(5)]
    sizes = [0] * 5
    for scene in order:
        fold = min(
            range(5), key=lambda k: (sizes[k], len(groups[k]), k)
        )
        groups[fold].add(scene)
        sizes[fold] += len(by_scene[scene])

    records = []
    covered = []
    for fold, validation_scenes in enumerate(groups):
        validation = [i for i in indices if scenes[i] in validation_scenes]
        fitting = [i for i in indices if scenes[i] not in validation_scenes]
        fitting_scenes = sorted({scenes[i] for i in fitting})

        require(len(fitting) == 636 and len(validation) == 159,
                f"Unexpected fold size: {fold}")
        require(not (set(fitting) & set(validation)),
                f"Image overlap in fold {fold}.")
        require(not (set(fitting_scenes) & validation_scenes),
                f"Scene overlap in fold {fold}.")
        require(index_hash(validation) == FOLD_HASHES[fold],
                f"Frozen validation-index hash mismatch: fold {fold}")

        small_rng = np.random.Generator(np.random.PCG64(1000 + fold))
        small_order = [
            fitting_scenes[int(i)]
            for i in small_rng.permutation(len(fitting_scenes))
        ]
        small_scenes = small_order[:math.ceil(0.10 * len(fitting_scenes))]
        small_scene_set = set(small_scenes)
        small_indices = [i for i in fitting if scenes[i] in small_scene_set]
        require(len(small_scenes) == 20 and bool(small_indices),
                f"Invalid small fitting subset: fold {fold}")

        records.append({
            "fold": fold,
            "fit_indices": fitting,
            "validation_indices": validation,
            "fit_scenes": fitting_scenes,
            "validation_scenes": sorted(validation_scenes),
            "fit_indices_sha256_int64_le": index_hash(fitting),
            "validation_indices_sha256_int64_le": index_hash(validation),
            "small_subset_seed": 1000 + fold,
            "small_fit_scenes": small_scenes,
            "small_fit_indices": small_indices,
            "small_fit_indices_sha256_int64_le": index_hash(small_indices),
        })
        covered.extend(validation)

    require(len(covered) == 795 and len(set(covered)) == 795,
            "Validation folds contain duplicates or omissions.")
    require(set(covered) == set(indices), "Incomplete development coverage.")
    return records


def aggregate(records, labels, expected_indices):
    result = {}
    expected = set(expected_indices)
    for label in labels:
        selected = [r for r in records if r["method"] == label]
        actual = [r["python_index"] for r in selected]
        require(len(actual) == len(expected) and set(actual) == expected,
                f"Incomplete or duplicated evaluation: {label}")
        result[label] = {
            key: math.fsum(r[key] for r in selected) / len(selected)
            for key in METRIC_KEYS
        }
    return result


def paired_counts(records, labels, tolerance):
    result = {}
    for label in labels:
        differences = [
            r["absrel_change_from_baseline"]
            for r in records if r["method"] == label
        ]
        result[label] = {
            "improved": sum(x < -tolerance for x in differences),
            "tied": sum(-tolerance <= x <= tolerance for x in differences),
            "worsened": sum(x > tolerance for x in differences),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Add --execute for CPU calibration.")
        print("No data libraries imported; no output files written.")
        return

    require(not OUT.exists(), f"Refusing to overwrite existing output: {OUT}")
    require_runtime()

    import h5py
    import numpy as np
    import scipy

    import nyu_calibration as calibration
    import nyu_metrics as metrics
    from nyu_data import (
        DATA_PATH, SPLIT_PATH, load_nyu_splits, read_nyu_sample,
    )

    baseline_summary = read_json(BASE / "summary.json")
    require(baseline_summary["status"] == "complete",
            "Development prediction run is incomplete.")
    require(baseline_summary["mode"] == "development"
            and baseline_summary["split"] == "development",
            "Expected development predictions.")

    for name, digest in baseline_summary["artifacts_sha256"].items():
        require(sha256_file(BASE / name) == digest,
                f"Baseline artifact hash mismatch: {name}")

    baseline_info = read_json(BASE / "run_info.json")
    require(baseline_info["mode"] == "development"
            and baseline_info["split"] == "development",
            "Invalid baseline run information.")
    require(
        baseline_info["purpose"] == "nyu_development_baseline_for_calibration",
        "Unexpected baseline purpose.",
    )

    # Verify the code/data definitions associated with the saved predictions.
    # No checkpoint weights or model are loaded.
    for name, record in baseline_info["source_files"].items():
        require(source_record_matches(record),
                f"Baseline source changed: {name}")

    with (BASE / "per_image_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        source_rows = list(csv.DictReader(file))

    splits = load_nyu_splits()
    indices = [int(i) for i in splits["development"]]
    test_indices = [int(i) for i in splits["test"]]
    require(
        len(source_rows) == baseline_summary["completed_images"]
        == baseline_summary["expected_images"]
        == baseline_info["expected_images"] == 795,
        "Unexpected development image count.",
    )
    require(
        [int(r["python_index"]) for r in source_rows]
        == baseline_info["python_indices"]
        == baseline_summary["python_indices"] == indices,
        "Development prediction order does not match the official split.",
    )
    require(not (set(indices) & set(test_indices)), "Split overlap.")

    source_by_index = {}
    for position, row in enumerate(source_rows):
        index = indices[position]
        require(int(row["split_position"]) == position
                and int(row["matlab_index"]) == index + 1,
                f"Invalid source row: {index}")
        require(row["prediction_file"] == f"predictions/{index:06d}.npy",
                f"Unexpected prediction path: {index}")
        require(0 < int(row["gt_valid_pixels"]) <= 426 * 560,
                f"Invalid valid-pixel count: {index}")
        source_by_index[index] = row

    source_paths = {
        **runtime_source_paths(),
        "entry": Path(__file__).resolve(),
        "calibration": ROOT / "scripts/nyu_calibration.py",
        "data_loader": ROOT / "scripts/nyu_data.py",
        "metrics": ROOT / "scripts/nyu_metrics.py",
    }
    input_paths = {
        "baseline_info": BASE / "run_info.json",
        "baseline_summary": BASE / "summary.json",
        "baseline_csv": BASE / "per_image_metrics.csv",
        "split": SPLIT_PATH,
        "protocol_at_run": ROOT / "reports/nyu_protocol.md",
    }
    watched = {**source_paths, **input_paths}
    initial_hashes = {name: sha256_file(path) for name, path in watched.items()}

    estimated_cache = 16 * sum(int(r["gt_valid_pixels"]) for r in source_rows)
    memory_lines = Path("/proc/meminfo").read_text().splitlines()
    available_memory = next(
        int(line.split()[1]) * 1024
        for line in memory_lines if line.startswith("MemAvailable:")
    )
    require(
        available_memory >= estimated_cache + 2 * 1024**3,
        "Insufficient available memory for the cache plus 2 GiB headroom.",
    )
    print(f"Estimated fitting arrays: {estimated_cache / 1024**3:.2f} GiB")
    print(f"Available system memory: {available_memory / 1024**3:.2f} GiB")

    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    cache = {}
    baseline_metrics = {}
    all_records = []
    max_baseline_metric_difference = 0.0
    core_labels = ("baseline",) + calibration.METHODS

    with h5py.File(DATA_PATH, "r") as dataset:
        scenes = read_strings(dataset, "scenes")
        scene_types = read_strings(dataset, "sceneTypes")
        development_scenes = {scenes[i] for i in indices}
        test_scenes = {scenes[i] for i in test_indices}
        require(len(development_scenes) == 249 and len(test_scenes) == 215,
                "Unexpected official scene counts.")
        require(not (development_scenes & test_scenes),
                "Official development/test scene overlap.")
        for scene in development_scenes:
            require(
                len({scene_types[i] for i in indices if scenes[i] == scene}) == 1,
                f"Inconsistent scene type: {scene}",
            )
        folds = make_folds(indices, scenes)

        def read_pair(index):
            require(index in source_by_index, "Attempted nondevelopment access.")
            row = source_by_index[index]
            payload = (BASE / row["prediction_file"]).read_bytes()
            require(hashlib.sha256(payload).hexdigest() == row["prediction_sha256"],
                    f"Prediction hash mismatch: {index}")
            prediction = np.load(io.BytesIO(payload), allow_pickle=False)
            require(prediction.shape == (480, 640)
                    and prediction.dtype == np.dtype("float32"),
                    f"Unexpected prediction format: {index}")
            require(np.isfinite(prediction).all() and (prediction > 0).all(),
                    f"Invalid prediction values: {index}")

            rgb, gt = read_nyu_sample(dataset, index)
            for name, array in (("rgb", rgb), ("gt", gt)):
                digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
                require(digest == row[f"{name}_array_sha256"],
                        f"{name} array hash mismatch: {index}")
            return prediction, gt

        # Prepare each development image once and independently recompute
        # its baseline metrics before using it in calibration.
        for position, index in enumerate(indices):
            prediction, gt = read_pair(index)
            observed = metrics.evaluate_nyu_depth(prediction, gt)
            row = source_by_index[index]

            for key in COUNT_KEYS:
                require(observed[key] == int(row[key]),
                        f"Baseline pixel-count mismatch: {index}, {key}")
            for key in METRIC_KEYS:
                difference = abs(observed[key] - float(row[key]))
                max_baseline_metric_difference = max(
                    max_baseline_metric_difference, difference
                )
                require(difference <= 1e-12,
                        f"Baseline metric mismatch: {index}, {key}")

            cache[index] = calibration.prepare_fit_data(prediction, gt)
            require(cache[index].valid_pixels == observed["gt_valid_pixels"],
                    f"Fitting/evaluation mask mismatch: {index}")
            baseline_metrics[index] = observed

            if (position + 1) % 100 == 0 or position + 1 == 795:
                print(f"Prepared and verified {position + 1}/795", flush=True)

        def evaluate_fold(fold, specifications):
            records = []
            for index in fold["validation_indices"]:
                prediction, gt = read_pair(index)
                prediction64 = prediction.astype(np.float64)
                base = baseline_metrics[index]
                for label, scale in specifications.items():
                    # Multiplication occurs in float64 BEFORE course clipping.
                    value = (
                        base if label == "baseline"
                        else metrics.evaluate_nyu_depth(prediction64 * scale, gt)
                    )
                    require(value["gt_valid_pixels"] == base["gt_valid_pixels"],
                            f"Evaluation mask changed: {index}, {label}")
                    records.append({
                        "fold": fold["fold"],
                        "python_index": index,
                        "matlab_index": index + 1,
                        "scene": scenes[index],
                        "scene_type": scene_types[index],
                        "method": label,
                        "scale": float(scale),
                        **value,
                        "absrel_change_from_baseline": value["abs_rel"] - base["abs_rel"],
                        "mean_raw_log_error": -cache[index].mean_log_ratio,
                        "mean_calibrated_log_error": (
                            math.log(scale) - cache[index].mean_log_ratio
                        ),
                        "within_image_log_variance": cache[index].within_log_variance,
                    })
            return records

        for fold in folds:
            fitted = {
                method: calibration.fit_scale(
                    (cache[i] for i in fold["fit_indices"]), method
                )
                for method in calibration.METHODS
            }
            specifications = {
                "baseline": 1.0,
                **{method: fitted[method]["scale"] for method in calibration.METHODS},
            }
            fold_rows = evaluate_fold(fold, specifications)
            fold["fits"] = fitted
            fold["validation_mean_metrics"] = aggregate(
                fold_rows, core_labels, fold["validation_indices"]
            )
            fold["validation_log_decomposition"] = {
                method: calibration.log_error_decomposition(
                    (cache[i] for i in fold["validation_indices"]), scale
                )
                for method, scale in specifications.items()
            }
            all_records.extend(fold_rows)

            for method in calibration.METHODS:
                score = fold["validation_mean_metrics"][method]["abs_rel"]
                print(
                    f"Fold {fold['fold'] + 1}/5 | {method} | "
                    f"s={fitted[method]['scale']:.8f} | AbsRel={score:.8f}",
                    flush=True,
                )

        means = aggregate(all_records, core_labels, indices)
        selected_method = calibration.select_method(means)
        print("Selected fitting rule:", selected_method, flush=True)

        # Fixed scene-count ablation; it does not alter the selected rule.
        for fold in folds:
            small_fit = calibration.fit_scale(
                (cache[i] for i in fold["small_fit_indices"]), selected_method
            )
            small_rows = evaluate_fold(
                fold, {"small_selected": small_fit["scale"]}
            )
            fold["small_fit"] = small_fit
            fold["small_validation_mean_metrics"] = aggregate(
                small_rows, ("small_selected",), fold["validation_indices"]
            )["small_selected"]
            fold["small_validation_log_decomposition"] = (
                calibration.log_error_decomposition(
                    (cache[i] for i in fold["validation_indices"]),
                    small_fit["scale"],
                )
            )
            all_records.extend(small_rows)
            print(
                f"Small-subset fold {fold['fold'] + 1}/5 | "
                f"images={small_fit['fit_images']} | "
                f"s={small_fit['scale']:.8f}",
                flush=True,
            )

    labels = core_labels + ("small_selected",)
    means = aggregate(all_records, labels, indices)
    for key in METRIC_KEYS:
        require(
            abs(means["baseline"][key]
                - baseline_summary["mean_per_image_metrics"][key]) <= 1e-12,
            f"Baseline aggregate mismatch: {key}",
        )
    require(len(all_records) == 795 * len(labels), "Unexpected result row count.")
    require("torch" not in sys.modules, "Unexpected torch import.")

    for name, path in watched.items():
        require(sha256_file(path) == initial_hashes[name],
                f"Source/input changed during calibration: {name}")

    position_of = {index: position for position, index in enumerate(indices)}
    all_records.sort(key=lambda r: (
        position_of[r["python_index"]], labels.index(r["method"])
    ))
    compute_seconds = time.perf_counter() - start

    run_info = {
        "started_at_utc": started_at,
        "purpose": "development_scene_grouped_scale_calibration_cv",
        "baseline_directory": BASE.relative_to(ROOT).as_posix(),
        "python_indices": indices,
        "methods": list(calibration.METHODS),
        "fold_seed": 42,
        "fold_generator": "PCG64",
        "small_subset_seeds": [1000 + k for k in range(5)],
        "source_files": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": initial_hashes[name],
            }
            for name, path in source_paths.items()
        },
        "input_records_at_run": {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": initial_hashes[name],
            }
            for name, path in input_paths.items()
        },
        "model_source_commit": baseline_info["source_commit"],
        "checkpoint_revision": baseline_info["checkpoint_revision"],
        "evaluation": baseline_info["evaluation"],
        "calibrated_evaluation_order": "float64 raw prediction * scale, then course clipping",
        "cdf_mass_rtol": calibration.CDF_MASS_RTOL,
        "selection_absrel_tolerance": calibration.SELECTION_ABSREL_TOL,
        "selection_tie_break": ["rmse_m ascending", "delta1 descending", *calibration.METHODS],
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "h5py_version": h5py.__version__,
        "platform": platform.platform(),
        "available_memory_bytes_at_start": available_memory,
        "fitting_array_bytes": sum(item.storage_bytes for item in cache.values()),
        "gpu_used": False,
        "test_depth_or_predictions_read": False,
    }

    summary = {
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_images": 795,
        "development_scenes": 249,
        "folds": 5,
        "validation_images_per_fold": 159,
        "methods": list(labels),
        "result_rows": len(all_records),
        "mean_out_of_fold_metrics": means,
        "paired_absrel_counts": paired_counts(
            all_records, labels, calibration.SELECTION_ABSREL_TOL
        ),
        "selected_method": selected_method,
        "small_selected_method": selected_method,
        "small_ablation_used_for_selection": False,
        "baseline_metrics_recomputed_images": 795,
        "maximum_baseline_metric_difference": max_baseline_metric_difference,
        "selection_note": "Cross-validation was used for method selection; not an independent final test.",
        "final_scale_frozen": False,
        "test_depth_or_predictions_read": False,
        "compute_wall_seconds": compute_seconds,
        "timing_scope": "CPU verification, data loading, fitting and evaluation; excludes result writing",
    }

    # Create only the final result directory, after all computations pass.
    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / "run_info.json", run_info)
    write_json(OUT / "fold_results.json", folds)
    with (OUT / "per_image_metrics.csv").open(
        "x", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)

    summary["artifacts_sha256"] = {
        name: sha256_file(OUT / name)
        for name in ("run_info.json", "fold_results.json", "per_image_metrics.csv")
    }
    write_json(OUT / "summary.json", summary)

    print("\nOUT-OF-FOLD METRICS")
    print(json.dumps(means, indent=2))
    print("PAIRED ABSREL COUNTS")
    print(json.dumps(summary["paired_absrel_counts"], indent=2))
    print("Selected fitting rule:", selected_method)
    print("Baseline metric maximum difference:", max_baseline_metric_difference)
    print("CPU cross-validation and fixed small-subset ablation: PASS")
    print("Final scale is not frozen; test predictions were not evaluated.")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
