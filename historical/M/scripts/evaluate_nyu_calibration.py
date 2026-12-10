"""Evaluate a frozen NYU calibration on existing test predictions.

Default execution is disabled. No model is loaded and no scale is fitted.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import platform
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches
import time


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/nyu/unidepth_v2_vits14/test_baseline"
FROZEN = (
    ROOT / "outputs/nyu/unidepth_v2_vits14"
    / "calibration_final/frozen_scale.json"
)
OUT = ROOT / "outputs/nyu/unidepth_v2_vits14/test_calibrated"

METRICS = ("abs_rel", "rmse_m", "delta1")
REGION_METRICS = METRICS + ("signed_error_m",)
COUNT_KEYS = (
    "gt_valid_pixels", "crop_pixels",
    "clipped_low_pixels", "clipped_high_pixels",
)
LABELS = ("baseline", "calibrated")

ABS_JUMP_M = 0.10
REL_JUMP = 0.10
RADIUS = 2

WARMUP_CALLS = 3
TIMED_BATCHES = 5
CALLS_PER_BATCH = 10


def apply_scale(prediction, scale):
    """Return a new float64 array; leave the raw prediction unchanged."""
    result = prediction.astype("float64", copy=True)
    result *= scale
    return result


def region_masks(ground_truth):
    """GT-only boundaries, detected before applying the evaluation crop."""
    import numpy as np
    from scipy.ndimage import binary_dilation
    from nyu_metrics import EVAL_CROP, MIN_DEPTH_M, MAX_DEPTH_M

    g = np.asarray(ground_truth, dtype=np.float64)
    valid = np.isfinite(g) & (g > MIN_DEPTH_M) & (g < MAX_DEPTH_M)
    seeds = np.zeros(g.shape, dtype=bool)

    def jumps(a, b, va, vb):
        pair = va & vb
        difference = np.zeros_like(a)
        np.subtract(a, b, out=difference, where=pair)
        np.abs(difference, out=difference)
        relative = np.zeros_like(a)
        np.divide(
            difference, np.minimum(a, b),
            out=relative, where=pair,
        )
        return pair & (difference >= ABS_JUMP_M) & (relative >= REL_JUMP)

    horizontal = jumps(
        g[:, :-1], g[:, 1:], valid[:, :-1], valid[:, 1:]
    )
    vertical = jumps(
        g[:-1, :], g[1:, :], valid[:-1, :], valid[1:, :]
    )
    seeds[:, :-1] |= horizontal
    seeds[:, 1:] |= horizontal
    seeds[:-1, :] |= vertical
    seeds[1:, :] |= vertical

    expanded = binary_dilation(
        seeds,
        structure=np.ones((2 * RADIUS + 1, 2 * RADIUS + 1), dtype=bool),
    )
    evaluation = np.zeros(g.shape, dtype=bool)
    evaluation[EVAL_CROP] = valid[EVAL_CROP]

    return evaluation, evaluation & expanded, evaluation & ~expanded


def region_metrics(prediction, ground_truth, mask):
    import numpy as np
    from nyu_metrics import MIN_DEPTH_M, MAX_DEPTH_M, DELTA1_THRESHOLD

    if not mask.any():
        raise ValueError("Empty diagnostic region.")

    p = np.clip(
        prediction[mask].astype(np.float64),
        MIN_DEPTH_M, MAX_DEPTH_M,
    )
    g = ground_truth[mask].astype(np.float64)
    error = p - g
    return {
        "abs_rel": float(np.mean(np.abs(error) / g)),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < DELTA1_THRESHOLD)),
        "signed_error_m": float(np.mean(error)),
    }


def benchmark_scale(prediction, scale):
    """Time the actual application function on a warmed in-memory array."""
    for _ in range(WARMUP_CALLS):
        apply_scale(prediction, scale)

    samples = []
    for _ in range(TIMED_BATCHES):
        start = time.perf_counter_ns()
        for _ in range(CALLS_PER_BATCH):
            result = apply_scale(prediction, scale)
        samples.append(
            (time.perf_counter_ns() - start) / 1e6 / CALLS_PER_BATCH
        )
    return samples, result


def column_mean(rows, key):
    return math.fsum(row[key] for row in rows) / len(rows)


def paired_counts(rows, key, tolerance):
    differences = [row[key] for row in rows]
    return {
        "improved": sum(value < -tolerance for value in differences),
        "tied": sum(-tolerance <= value <= tolerance for value in differences),
        "worsened": sum(value > tolerance for value in differences),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Add --execute for frozen-scale evaluation.")
        print("No data libraries imported; no output files written.")
        return

    from run_nyu_calibration import (
        require, read_json, write_json, sha256_file,
        read_strings, index_hash,
    )

    require(not OUT.exists(), f"Refusing to overwrite existing output: {OUT}")
    require_runtime()

    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    frozen = read_json(FROZEN)
    scale = float(frozen["scale"])
    require(
        frozen["status"] == "frozen"
        and frozen["fit_split"] == "development"
        and frozen["fit_images"] == 795
        and frozen["test_depth_or_predictions_read"] is False,
        "Invalid freeze record.",
    )
    require(
        math.isfinite(scale) and scale > 0
        and scale == float.fromhex(frozen["scale_hex"])
        and scale == frozen["final_fit"]["scale"],
        "Invalid or inconsistent frozen scale.",
    )

    for name, record in frozen["source_files"].items():
        require(
            source_record_matches(record),
            f"Frozen source changed: {name}",
        )
    for name, record in frozen["input_records_at_freeze"].items():
        if name == "protocol_at_freeze":
            continue
        require(
            sha256_file(ROOT / record["path"]) == record["sha256"],
            f"Frozen input changed: {name}",
        )

    baseline_summary = read_json(BASE / "summary.json")
    require(
        baseline_summary["status"] == "complete"
        and baseline_summary["mode"] == "test"
        and baseline_summary["completed_images"] == 654,
        "Expected a complete 654-image test baseline.",
    )
    for name, digest in baseline_summary["artifacts_sha256"].items():
        require(
            sha256_file(BASE / name) == digest,
            f"Test baseline artifact changed: {name}",
        )
    baseline_info = read_json(BASE / "run_info.json")
    development_info = read_json(
        ROOT / frozen["input_records_at_freeze"]["baseline_info"]["path"]
    )

    for key in (
        "source_commit", "checkpoint_revision", "checkpoint_sha256",
        "model_variant", "rgb_only", "batch_size", "resolution_policy",
        "network_input", "parameter_dtype", "precision",
        "prediction_shape", "prediction_dtype", "depth_unit",
        "saved_predictions", "evaluation",
    ):
        require(
            baseline_info[key] == development_info[key],
            f"Development/test inference protocol mismatch: {key}",
        )

    for key in (
        "crop_yx", "gt_range_m", "gt_endpoints",
        "prediction_clip_range_m", "mask", "delta1_threshold",
    ):
        require(
            baseline_info["evaluation"][key] == frozen["evaluation"][key],
            f"Frozen evaluation protocol mismatch: {key}",
        )

    for key in ("data_loader", "metrics"):
        require(
            baseline_info["source_files"][key]["sha256"]
            == frozen["source_files"][key]["sha256"],
            f"Historical/current helper mismatch: {key}",
        )

    source_paths = {
        **runtime_source_paths(),
        "evaluation_entry": Path(__file__).resolve(),
        **{
            name: ROOT / record["path"]
            for name, record in frozen["source_files"].items()
        },
    }
    input_paths = {
        "frozen_scale": FROZEN,
        "test_info": BASE / "run_info.json",
        "test_summary": BASE / "summary.json",
        "test_csv": BASE / "per_image_metrics.csv",
        "protocol_at_evaluation": ROOT / "reports/nyu_protocol.md",
        **{
            f"freeze_{name}": ROOT / record["path"]
            for name, record in frozen["input_records_at_freeze"].items()
            if name != "protocol_at_freeze"
        },
    }
    watched = {
        **{f"source:{key}": path for key, path in source_paths.items()},
        **{f"input:{key}": path for key, path in input_paths.items()},
    }
    initial_hashes = {
        key: sha256_file(path) for key, path in watched.items()
    }

    import h5py
    import numpy as np
    import scipy

    from nyu_data import DATA_PATH, load_nyu_splits, read_nyu_sample
    from nyu_metrics import evaluate_nyu_depth

    require(
        np.__version__ == frozen["numpy_version"],
        "NumPy version differs from the frozen fitting environment.",
    )

    splits = load_nyu_splits()
    indices = [int(i) for i in splits["test"]]
    development = [int(i) for i in splits["development"]]
    require(
        development == frozen["python_indices"]
        and not (set(indices) & set(development)),
        "Frozen development indices or split isolation changed.",
    )

    with (BASE / "per_image_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        source_rows = list(csv.DictReader(file))
    require(
        len(source_rows) == len(indices) == 654
        and [int(row["python_index"]) for row in source_rows]
        == baseline_info["python_indices"]
        == baseline_summary["python_indices"]
        == indices,
        "Test indices or prediction order changed.",
    )

    records = []
    maximum_baseline_difference = 0.0
    print("Frozen method:", frozen["method"])
    print("Frozen scale:", repr(scale))

    with h5py.File(DATA_PATH, "r") as dataset:
        scenes = read_strings(dataset, "scenes")
        scene_types = read_strings(dataset, "sceneTypes")
        require(
            {scenes[i] for i in indices}.isdisjoint(
                frozen["development_scene_names"]
            ),
            "Development/test scene overlap.",
        )

        for position, (index, source) in enumerate(zip(indices, source_rows)):
            require(
                int(source["split_position"]) == position
                and int(source["matlab_index"]) == index + 1
                and source["prediction_file"] == f"predictions/{index:06d}.npy",
                f"Invalid prediction association: {index}",
            )
            payload = (BASE / source["prediction_file"]).read_bytes()
            require(
                hashlib.sha256(payload).hexdigest() == source["prediction_sha256"],
                f"Prediction hash mismatch: {index}",
            )
            raw = np.load(io.BytesIO(payload), allow_pickle=False)
            require(
                raw.shape == (480, 640)
                and raw.dtype == np.dtype("float32")
                and np.isfinite(raw).all()
                and (raw > 0).all(),
                f"Invalid raw prediction: {index}",
            )

            rgb, gt = read_nyu_sample(dataset, index)
            for name, array in (("rgb", rgb), ("gt", gt)):
                require(
                    hashlib.sha256(array.tobytes(order="C")).hexdigest()
                    == source[f"{name}_array_sha256"],
                    f"{name} array hash mismatch: {index}",
                )

            calibrated = apply_scale(raw, scale)
            valid, boundary, nonboundary = region_masks(gt)
            require(
                boundary.any() and nonboundary.any(),
                f"Missing diagnostic region: {index}",
            )

            row = {
                "split_position": position,
                "python_index": index,
                "matlab_index": index + 1,
                "scene": scenes[index],
                "scene_type": scene_types[index],
                "scale": scale,
                "boundary_pixels": int(boundary.sum()),
                "nonboundary_pixels": int(nonboundary.sum()),
                "boundary_fraction": float(boundary.sum() / valid.sum()),
                "boundary_mean_gt_depth_m": float(
                    gt[boundary].astype(np.float64).mean()
                ),
                "nonboundary_mean_gt_depth_m": float(
                    gt[nonboundary].astype(np.float64).mean()
                ),
            }

            for label, prediction in (
                ("baseline", raw), ("calibrated", calibrated)
            ):
                measured = evaluate_nyu_depth(prediction, gt)
                require(
                    measured["gt_valid_pixels"] == int(valid.sum()),
                    f"Diagnostic/course mask mismatch: {index}",
                )
                if label == "baseline":
                    for key in COUNT_KEYS:
                        require(
                            measured[key] == int(source[key]),
                            f"Baseline count mismatch: {index}, {key}",
                        )
                    for key in METRICS:
                        difference = abs(measured[key] - float(source[key]))
                        maximum_baseline_difference = max(
                            maximum_baseline_difference, difference
                        )
                        require(
                            difference <= 1e-12,
                            f"Baseline metric mismatch: {index}, {key}",
                        )

                for key, value in measured.items():
                    row[f"{label}_{key}"] = value
                row[f"{label}_signed_error_m"] = region_metrics(
                    prediction, gt, valid
                )["signed_error_m"]

                for region, mask in (
                    ("boundary", boundary), ("nonboundary", nonboundary)
                ):
                    for key, value in region_metrics(
                        prediction, gt, mask
                    ).items():
                        row[f"{label}_{region}_{key}"] = value

            for region in ("", "boundary_", "nonboundary_"):
                row[f"{region}absrel_change"] = (
                    row[f"calibrated_{region}abs_rel"]
                    - row[f"baseline_{region}abs_rel"]
                )

            samples, timed_result = benchmark_scale(raw, scale)
            require(
                np.array_equal(timed_result, calibrated),
                f"Timed/evaluated application mismatch: {index}",
            )
            require(
                all(math.isfinite(value) and value > 0 for value in samples),
                f"Invalid timing sample: {index}",
            )
            for number, value in enumerate(samples, start=1):
                row[f"postprocess_batch_{number}_ms"] = value
            row["postprocess_mean_ms"] = math.fsum(samples) / len(samples)

            records.append(row)
            if (position + 1) % 100 == 0 or position + 1 == 654:
                print(f"Evaluated and timed {position + 1}/654", flush=True)

    means = {
        label: {
            key: column_mean(records, f"{label}_{key}") for key in METRICS
        }
        for label in LABELS
    }
    for key in METRICS:
        require(
            abs(means["baseline"][key]
                - baseline_summary["mean_per_image_metrics"][key]) <= 1e-12,
            f"Baseline aggregate mismatch: {key}",
        )

    regional = {
        region: {
            label: {
                key: column_mean(records, f"{label}_{region}_{key}")
                for key in REGION_METRICS
            }
            for label in LABELS
        }
        for region in ("boundary", "nonboundary")
    }
    mean_boundary_fraction = column_mean(records, "boundary_fraction")
    baseline_higher_boundary = sum(
        row["baseline_boundary_abs_rel"] > row["baseline_nonboundary_abs_rel"]
        for row in records
    )

    # Historical GT-boundary diagnostic: a consistency check, not tuning.
    reference = {
        "boundary": {
            "abs_rel": 0.17841321677411526,
            "rmse_m": 0.6237736399650655,
            "delta1": 0.7543354939754512,
            "signed_error_m": 0.08090455666298386,
        },
        "nonboundary": {
            "abs_rel": 0.11076751922495182,
            "rmse_m": 0.378093063312164,
            "delta1": 0.9000089833136384,
            "signed_error_m": 0.06709043457292474,
        },
    }
    reference_differences = [
        abs(regional[region]["baseline"][key] - expected)
        for region, values in reference.items()
        for key, expected in values.items()
    ] + [abs(mean_boundary_fraction - 0.04962580657235975)]
    require(
        max(reference_differences) <= 1e-6
        and baseline_higher_boundary == 608,
        "Boundary baseline differs from the historical diagnostic; stop and inspect.",
    )

    require(
        "torch" not in sys.modules and "nyu_calibration" not in sys.modules,
        "Unexpected model or fitting-module import.",
    )
    for name, path in watched.items():
        require(
            sha256_file(path) == initial_hashes[name],
            f"Source/input changed during evaluation: {name}",
        )

    def file_records(paths, prefix):
        return {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": initial_hashes[f"{prefix}:{name}"],
            }
            for name, path in paths.items()
        }

    cpu_name = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unavailable",
    )
    image_times = [row["postprocess_mean_ms"] for row in records]
    tolerance = float(frozen["selection_absrel_tolerance"])

    boundary_definition = {
        "absolute_jump_m_at_least": ABS_JUMP_M,
        "jump_over_nearer_gt_at_least": REL_JUMP,
        "neighbor_directions": "horizontal and vertical",
        "both_endpoints_marked": True,
        "square_dilation_radius_pixels": RADIUS,
        "mask_source": "GT only; detect and dilate before course crop",
        "prediction_processing": "fixed scale first, then course clipping",
        "aggregation": "equal weight per image; all 654 have both regions",
    }

    run_info = {
        "started_at_utc": started_at,
        "purpose": "frozen_development_scale_on_full_nyu_test",
        "method": frozen["method"],
        "scale": scale,
        "frozen_at_utc": frozen["frozen_at_utc"],
        "python_indices": indices,
        "indices_sha256_int64_le": index_hash(indices),
        "evaluation": frozen["evaluation"],
        "boundary_definition": boundary_definition,
        "source_files": file_records(source_paths, "source"),
        "input_records": file_records(input_paths, "input"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "h5py_version": h5py.__version__,
        "platform": platform.platform(),
        "cpu_model_name": cpu_name,
        "logical_cpu_count": os.cpu_count(),
        "model_inference_repeated": False,
        "gpu_used": False,
        "scale_fitted_or_selected_in_this_run": False,
        "calibrated_prediction_arrays_saved": False,
    }

    summary = {
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_images": len(records),
        "method": frozen["method"],
        "scale": scale,
        "mean_per_image_metrics": means,
        "calibrated_minus_baseline": {
            key: means["calibrated"][key] - means["baseline"][key]
            for key in METRICS
        },
        "mean_signed_error_m": {
            label: column_mean(records, f"{label}_signed_error_m")
            for label in LABELS
        },
        "paired_absrel_counts": {
            "all": paired_counts(records, "absrel_change", tolerance),
            "boundary": paired_counts(
                records, "boundary_absrel_change", tolerance
            ),
            "nonboundary": paired_counts(
                records, "nonboundary_absrel_change", tolerance
            ),
        },
        "paired_absrel_tolerance": tolerance,
        "boundary_diagnostics": {
            "definition": boundary_definition,
            "images_with_both_regions": len(records),
            "mean_boundary_fraction_per_image": mean_boundary_fraction,
            "mean_gt_depth_m": {
                region: column_mean(records, f"{region}_mean_gt_depth_m")
                for region in ("boundary", "nonboundary")
            },
            "mean_per_image_region_metrics": regional,
            "images_with_higher_boundary_absrel": {
                label: sum(
                    row[f"{label}_boundary_abs_rel"]
                    > row[f"{label}_nonboundary_abs_rel"]
                    for row in records
                )
                for label in LABELS
            },
            "historical_baseline_maximum_difference": max(reference_differences),
            "historical_baseline_comparison_tolerance": 1e-6,
        },
        "postprocess_timing": {
            "scope": (
                "CPU float32-to-float64 conversion, allocation and scale"
                " multiplication through apply_scale; excludes model inference,"
                " GPU-to-CPU transfer, IO, clipping and metrics"
            ),
            "cache_condition": "repeated calls on warmed in-memory image",
            "warmup_calls_per_image": WARMUP_CALLS,
            "timed_batches_per_image": TIMED_BATCHES,
            "calls_per_batch": CALLS_PER_BATCH,
            "timed_calls": len(records) * TIMED_BATCHES * CALLS_PER_BATCH,
            "mean_ms_per_image": column_mean(records, "postprocess_mean_ms"),
            "median_of_image_means_ms": float(np.median(image_times)),
            "p95_of_image_means_ms": float(np.percentile(image_times, 95)),
            "timer_resolution_seconds": time.get_clock_info("perf_counter").resolution,
            "not_an_end_to_end_benchmark": True,
        },
        "reused_baseline_inference_statistics": {
            "mean_infer_ms": baseline_summary["mean_infer_ms"],
            "peak_allocated_bytes": baseline_summary["peak_allocated_bytes"],
            "peak_reserved_bytes": baseline_summary["peak_reserved_bytes"],
            "timing_scope": baseline_info["timing_scope"],
            "remeasured_in_this_run": False,
        },
        "baseline_metric_maximum_difference": maximum_baseline_difference,
        "compute_wall_seconds": time.perf_counter() - started,
        "compute_wall_scope": "verification, evaluation and CPU timing; excludes writing",
        "visual_comparison": "pending",
    }

    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / "run_info.json", run_info)
    with (OUT / "per_image_metrics.csv").open(
        "x", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    with (OUT / "per_image_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        loaded = list(csv.DictReader(file))
    require(len(loaded) == len(records), "Saved CSV row-count mismatch.")
    for original, saved in zip(records, loaded):
        require(
            all(saved[key] == str(value) for key, value in original.items()),
            "Saved CSV readback mismatch.",
        )

    summary["saved_metric_readback_passed"] = True
    summary["artifacts_sha256"] = {
        name: sha256_file(OUT / name)
        for name in ("run_info.json", "per_image_metrics.csv")
    }
    write_json(OUT / "summary.json", summary)

    import json
    for title, value in (
        ("TEST METRICS", means),
        ("PAIRED ABSREL COUNTS", summary["paired_absrel_counts"]),
        ("BOUNDARY DIAGNOSTICS", summary["boundary_diagnostics"]),
        ("POSTPROCESS TIMING", summary["postprocess_timing"]),
    ):
        print("\n" + title)
        print(json.dumps(value, indent=2))
    print("Baseline metric maximum difference:", maximum_baseline_difference)
    print("Frozen-scale test evaluation, diagnostics and CPU timing: PASS")
    print("Visual comparison is still required.")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
