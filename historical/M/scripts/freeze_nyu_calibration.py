"""Fit and freeze one global scale using all NYU development images.

Without --execute, no data libraries are imported and no files are written.
This entry never evaluates test predictions or reads test depth arrays.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches
import time


ROOT = Path(__file__).resolve().parents[1]
DEST = (
    ROOT
    / "outputs/nyu/unidepth_v2_vits14/calibration_final"
    / "frozen_scale.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Add --execute to fit and freeze the scale.")
        print("No data libraries imported; no output files written.")
        return

    from run_nyu_calibration import (
        BASE,
        OUT as CV,
        require,
        read_json,
        write_json,
        sha256_file,
        index_hash,
        read_strings,
    )

    require(
        not DEST.parent.exists(),
        f"Refusing to overwrite existing output: {DEST.parent}",
    )
    require_runtime()

    started = time.perf_counter()

    cv_summary = read_json(CV / "summary.json")
    require(cv_summary["status"] == "complete", "Incomplete CV run.")
    require(
        cv_summary["development_images"] == 795
        and cv_summary["folds"] == 5
        and cv_summary["result_rows"] == 3975,
        "Unexpected CV dimensions.",
    )
    require(
        cv_summary["small_ablation_used_for_selection"] is False
        and cv_summary["test_depth_or_predictions_read"] is False,
        "Unexpected CV selection or data-access policy.",
    )

    for name, digest in cv_summary["artifacts_sha256"].items():
        require(
            sha256_file(CV / name) == digest,
            f"CV artifact hash mismatch: {name}",
        )

    cv_info = read_json(CV / "run_info.json")
    require(
        cv_info["purpose"] == "development_scene_grouped_scale_calibration_cv",
        "Unexpected CV purpose.",
    )
    require(
        cv_info["baseline_directory"] == BASE.relative_to(ROOT).as_posix(),
        "Unexpected development baseline directory.",
    )

    for name, record in cv_info["source_files"].items():
        require(
            source_record_matches(record),
            f"CV source changed: {name}",
        )

    for name, record in cv_info["input_records_at_run"].items():
        # The protocol may receive progress notes after the CV run.
        # Its historical hash remains preserved in the original CV record.
        if name == "protocol_at_run":
            continue
        require(
            sha256_file(ROOT / record["path"]) == record["sha256"],
            f"CV input changed: {name}",
        )

    source_paths = {
        **runtime_source_paths(),
        "freeze_entry": Path(__file__).resolve(),
        **{
            name: ROOT / record["path"]
            for name, record in cv_info["source_files"].items()
        },
    }
    input_paths = {
        "cv_summary": CV / "summary.json",
        "cv_run_info": CV / "run_info.json",
        "cv_folds": CV / "fold_results.json",
        "cv_per_image_metrics": CV / "per_image_metrics.csv",
        **{
            name: ROOT / record["path"]
            for name, record in cv_info["input_records_at_run"].items()
            if name != "protocol_at_run"
        },
        "protocol_at_freeze": ROOT / "reports/nyu_protocol.md",
    }
    watched = {
        **{f"source:{name}": path for name, path in source_paths.items()},
        **{f"input:{name}": path for name, path in input_paths.items()},
    }
    initial_hashes = {
        name: sha256_file(path) for name, path in watched.items()
    }

    import h5py
    import numpy as np
    import scipy

    import nyu_calibration as calibration
    from nyu_data import DATA_PATH, load_nyu_splits, read_nyu_sample

    require(
        np.__version__ == cv_info["numpy_version"],
        "NumPy version differs from the reviewed CV run.",
    )
    require(
        calibration.CDF_MASS_RTOL == cv_info["cdf_mass_rtol"]
        and calibration.SELECTION_ABSREL_TOL
        == cv_info["selection_absrel_tolerance"],
        "Numerical or selection policy changed.",
    )

    selected_method = calibration.select_method(
        cv_summary["mean_out_of_fold_metrics"]
    )
    require(
        selected_method == cv_summary["selected_method"]
        == cv_summary["small_selected_method"],
        "Selected fitting rule does not match the CV record.",
    )

    splits = load_nyu_splits()
    indices = [int(i) for i in splits["development"]]
    test_indices = [int(i) for i in splits["test"]]
    require(len(indices) == 795, "Expected 795 development images.")
    require(
        not (set(indices) & set(test_indices)),
        "Development/test index overlap.",
    )

    baseline_info = read_json(BASE / "run_info.json")
    baseline_summary = read_json(BASE / "summary.json")
    with (BASE / "per_image_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    require(
        baseline_summary["status"] == "complete"
        and baseline_info["mode"] == "development",
        "Expected complete development predictions.",
    )
    require(
        len(rows) == 795
        and [int(row["python_index"]) for row in rows]
        == baseline_info["python_indices"]
        == baseline_summary["python_indices"]
        == cv_info["python_indices"]
        == indices,
        "Development prediction indices or order changed.",
    )

    estimated_cache = 16 * sum(int(row["gt_valid_pixels"]) for row in rows)
    available_memory = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    require(
        available_memory >= estimated_cache + 2 * 1024**3,
        "Insufficient available memory for the cache plus 2 GiB headroom.",
    )
    print("Selected fitting rule:", selected_method)
    print(f"Estimated fitting arrays: {estimated_cache / 1024**3:.2f} GiB")
    print(f"Available system memory: {available_memory / 1024**3:.2f} GiB")

    cache = []

    with h5py.File(DATA_PATH, "r") as dataset:
        scenes = read_strings(dataset, "scenes")
        development_scenes = {scenes[i] for i in indices}
        test_scenes = {scenes[i] for i in test_indices}
        require(
            len(development_scenes) == 249
            and len(test_scenes) == 215
            and not (development_scenes & test_scenes),
            "Unexpected scene counts or scene overlap.",
        )

        for position, (index, row) in enumerate(zip(indices, rows)):
            require(
                int(row["split_position"]) == position
                and int(row["matlab_index"]) == index + 1
                and row["prediction_file"] == f"predictions/{index:06d}.npy",
                f"Invalid prediction association: {index}",
            )

            payload = (BASE / row["prediction_file"]).read_bytes()
            require(
                hashlib.sha256(payload).hexdigest()
                == row["prediction_sha256"],
                f"Prediction hash mismatch: {index}",
            )
            prediction = np.load(io.BytesIO(payload), allow_pickle=False)
            require(
                prediction.shape == (480, 640)
                and prediction.dtype == np.dtype("float32"),
                f"Unexpected prediction format: {index}",
            )

            rgb, gt = read_nyu_sample(dataset, index)
            for name, array in (("rgb", rgb), ("gt", gt)):
                require(
                    hashlib.sha256(array.tobytes(order="C")).hexdigest()
                    == row[f"{name}_array_sha256"],
                    f"{name} array hash mismatch: {index}",
                )

            item = calibration.prepare_fit_data(prediction, gt)
            require(
                item.valid_pixels == int(row["gt_valid_pixels"]),
                f"Fitting mask changed: {index}",
            )
            cache.append(item)

            if (position + 1) % 100 == 0 or position + 1 == 795:
                print(f"Prepared and verified {position + 1}/795", flush=True)

    # Exactly one final fit with the selected rule on all development images.
    # The five fold-specific scales are not averaged.
    final_fit = calibration.fit_scale(cache, selected_method)
    require(final_fit["fit_images"] == 795, "Incomplete final fit.")
    require(
        final_fit["fit_valid_pixels"]
        == sum(int(row["gt_valid_pixels"]) for row in rows),
        "Unexpected final fitting pixel count.",
    )
    require("torch" not in sys.modules, "Unexpected torch import.")

    for name, path in watched.items():
        require(
            sha256_file(path) == initial_hashes[name],
            f"Source/input changed during final fitting: {name}",
        )

    def file_records(paths, prefix):
        return {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": initial_hashes[f"{prefix}:{name}"],
            }
            for name, path in paths.items()
        }

    evaluation = {
        key: value
        for key, value in cv_info["evaluation"].items()
        if key != "scale_alignment"
    }
    evaluation["test_gt_scale_alignment"] = False
    evaluation["prediction_processing"] = (
        "raw prediction -> float64 -> multiply one frozen global scale"
        " -> course clipping for metrics"
    )

    record = {
        "schema_version": 1,
        "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "development_supervised_global_scale_calibration",
        "method": selected_method,
        "scale": final_fit["scale"],
        "scale_hex": float(final_fit["scale"]).hex(),
        "final_fit": final_fit,
        "fit_split": "development",
        "fit_images": 795,
        "fit_scenes": 249,
        "python_indices": indices,
        "indices_sha256_int64_le": index_hash(indices),
        "development_scene_names": sorted(development_scenes),
        "fit_precision": "float64",
        "fit_prediction_clipping": False,
        "fit_weighting": "equal image weight in the specified fitting loss",
        "cdf_mass_rtol": calibration.CDF_MASS_RTOL,
        "selection_absrel_tolerance": calibration.SELECTION_ABSREL_TOL,
        "selection_cv_metrics": cv_summary["mean_out_of_fold_metrics"],
        "small_ablation_used_for_selection": False,
        "selection_note": (
            "CV was used for method selection. The final scale is refitted"
            " on all development images; no independent score is claimed"
            " from those same fitting images."
        ),
        "evaluation": evaluation,
        "model_source_commit": cv_info["model_source_commit"],
        "checkpoint_revision": cv_info["checkpoint_revision"],
        "source_files": file_records(source_paths, "source"),
        "input_records_at_freeze": file_records(input_paths, "input"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "h5py_version": h5py.__version__,
        "fitting_array_bytes": sum(item.storage_bytes for item in cache),
        "compute_wall_seconds": time.perf_counter() - started,
        "timing_scope": "CPU verification, loading and final fitting; excludes writing",
        "gpu_used": False,
        "test_depth_or_predictions_read": False,
    }

    # Only create the permanent freeze artifact after all checks and fitting pass.
    DEST.parent.mkdir(parents=True, exist_ok=False)
    write_json(DEST, record)
    require(read_json(DEST) == record, "Frozen configuration readback failed.")

    print("\nFinal fitting and freeze: PASS")
    print("Method:", selected_method)
    print("Final scale:", repr(final_fit["scale"]))
    print("Fitting images:", final_fit["fit_images"])
    print("Fitting valid pixels:", final_fit["fit_valid_pixels"])
    print("Frozen file SHA256:", sha256_file(DEST))
    print("Test predictions were not evaluated.")
    print("Saved to:", DEST)


if __name__ == "__main__":
    main()
