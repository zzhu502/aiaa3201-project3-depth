"""Depth-aware background blur using cached NYU predictions.

No GT depth, model inference or scale fitting is used.
Default execution is disabled.
"""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys

from nyu_runtime import require_runtime, runtime_source_paths, source_record_matches


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/nyu/unidepth_v2_vits14/test_baseline"
TEST = ROOT / "outputs/nyu/unidepth_v2_vits14/test_calibrated"
FROZEN = (
    ROOT / "outputs/nyu/unidepth_v2_vits14"
    / "calibration_final/frozen_scale.json"
)
OUT = ROOT / "outputs/nyu/unidepth_v2_vits14/application_blur"

CASE_IDS = (0, 769, 1448)
SHARP_LIMIT_M = 2.0
TRANSITION_M = 0.5
BLUR_SIGMA_PX = 8.0
BLUR_TRUNCATE = 3.0


def blur_weight(depth):
    import numpy as np

    depth = np.asarray(depth, dtype=np.float64)
    if not np.isfinite(depth).all() or not (depth > 0).all():
        raise ValueError("Application depth must be finite and positive.")
    t = np.clip((depth - SHARP_LIMIT_M) / TRANSITION_M, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_blurred_rgb(rgb):
    import numpy as np
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(
        rgb.astype(np.float64),
        sigma=(BLUR_SIGMA_PX, BLUR_SIGMA_PX, 0.0),
        mode="reflect",
        truncate=BLUR_TRUNCATE,
    )


def composite(rgb, blurred, weight):
    import numpy as np

    alpha = weight[..., None]
    mixed = rgb.astype(np.float64) * (1.0 - alpha) + blurred * alpha
    return np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not args.execute:
        print("Execution disabled. Add --execute to render the application.")
        print("No data/plotting libraries imported; no files written.")
        return

    from run_nyu_calibration import (
        require, read_json, write_json, sha256_file,
    )

    require(not OUT.exists(), f"Refusing to overwrite existing output: {OUT}")
    require_runtime()

    info = read_json(TEST / "run_info.json")
    frozen = read_json(FROZEN)
    scale = float(frozen["scale"])
    require(
        frozen["status"] == "frozen"
        and scale == info["scale"],
        "Frozen/evaluated scale mismatch.",
    )

    for key, path in (
        ("frozen_scale", FROZEN),
        ("test_csv", BASE / "per_image_metrics.csv"),
        ("test_info", BASE / "run_info.json"),
    ):
        require(
            sha256_file(path) == info["input_records"][key]["sha256"],
            f"Recorded input changed: {key}",
        )

    for name, record in info["source_files"].items():
        require(
            source_record_matches(record),
            f"Evaluated source changed: {name}",
        )

    source_paths = {
        **runtime_source_paths(),
        "application_entry": Path(__file__).resolve(),
        **{
            name: ROOT / record["path"]
            for name, record in info["source_files"].items()
        },
    }
    input_paths = {
        "frozen_scale": FROZEN,
        "test_info": TEST / "run_info.json",
        "baseline_info": BASE / "run_info.json",
        "baseline_manifest": BASE / "per_image_metrics.csv",
    }
    watched = {
        **{f"source:{key}": path for key, path in source_paths.items()},
        **{f"input:{key}": path for key, path in input_paths.items()},
    }
    initial_hashes = {
        key: sha256_file(path) for key, path in watched.items()
    }

    baseline_info = read_json(BASE / "run_info.json")
    require(
        baseline_info["preview_python_indices"] == list(CASE_IDS),
        "Application cases differ from the original fixed previews.",
    )
    with (BASE / "per_image_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        source_rows = list(csv.DictReader(file))
    manifest = {int(row["python_index"]): row for row in source_rows}
    require(len(source_rows) == len(manifest) == 654, "Invalid source manifest.")

    import h5py
    import numpy as np
    import scipy
    import PIL
    from PIL import Image
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    from evaluate_nyu_calibration import apply_scale

    require(
        np.__version__ == frozen["numpy_version"],
        "Unexpected NumPy version.",
    )

    cases = {}
    records = []

    # Read only the RGB dataset. No GT depth dataset is accessed.
    with h5py.File(ROOT / baseline_info["data_file"], "r") as dataset:
        images = dataset["images"]
        require(
            images.shape == (1449, 3, 640, 480)
            and images.dtype == np.dtype("uint8"),
            "Unexpected RGB storage format.",
        )

        for index in CASE_IDS:
            source = manifest[index]
            require(
                source["prediction_file"] == f"predictions/{index:06d}.npy",
                f"Unexpected prediction path: {index}",
            )
            payload = (BASE / source["prediction_file"]).read_bytes()
            require(
                hashlib.sha256(payload).hexdigest() == source["prediction_sha256"],
                f"Prediction hash mismatch: {index}",
            )
            raw = np.load(io.BytesIO(payload), allow_pickle=False)
            require(
                raw.shape == (480, 640)
                and raw.dtype == np.dtype("float32"),
                f"Unexpected prediction format: {index}",
            )

            rgb = np.ascontiguousarray(images[index].transpose(2, 1, 0))
            require(
                hashlib.sha256(rgb.tobytes()).hexdigest()
                == source["rgb_array_sha256"],
                f"RGB hash mismatch: {index}",
            )

            predictions = {
                "baseline": raw.astype(np.float64),
                "calibrated": apply_scale(raw, scale),
            }
            blurred = make_blurred_rgb(rgb)
            weights = {
                label: blur_weight(depth)
                for label, depth in predictions.items()
            }
            rendered = {
                label: composite(rgb, blurred, weights[label])
                for label in predictions
            }

            if scale <= 1.0:
                require(
                    (weights["calibrated"] <= weights["baseline"] + 1e-12).all(),
                    "Unexpected blur-weight ordering.",
                )

            cases[index] = {
                "rgb": rgb,
                "predictions": predictions,
                "rendered": rendered,
            }
            records.append({
                "python_index": index,
                "matlab_index": index + 1,
                "rgb_array_sha256": source["rgb_array_sha256"],
                "prediction_sha256": source["prediction_sha256"],
                "effect_statistics_not_accuracy_metrics": {
                    label: {
                        "mean_blur_weight": float(weight.mean()),
                        "nonzero_blur_fraction": float(np.mean(weight > 0)),
                        "full_blur_fraction": float(np.mean(weight == 1)),
                    }
                    for label, weight in weights.items()
                },
                "fraction_pixels_with_changed_rendering": float(np.mean(
                    np.any(
                        rendered["baseline"] != rendered["calibrated"],
                        axis=2,
                    )
                )),
            })

    require(
        "torch" not in sys.modules and "nyu_calibration" not in sys.modules,
        "Unexpected model or fitting-module import.",
    )
    for name, path in watched.items():
        require(
            sha256_file(path) == initial_hashes[name],
            f"Source/input changed: {name}",
        )

    OUT.mkdir(parents=True, exist_ok=False)
    artifacts = []

    # Full-resolution application outputs, for submission and inspection.
    for index, case in cases.items():
        for label, rendered in case["rendered"].items():
            name = f"{index:06d}_{label}_blur.png"
            Image.fromarray(rendered).save(OUT / name)
            with Image.open(OUT / name) as saved:
                require(
                    np.array_equal(np.asarray(saved), rendered),
                    f"Application PNG readback mismatch: {name}",
                )
            artifacts.append(name)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(
        3, 5, figsize=(16, 9), constrained_layout=True
    )
    norm = Normalize(0.0, 10.0)

    for row, index in enumerate(CASE_IDS):
        case = cases[index]
        axes[row, 0].imshow(case["rgb"], interpolation="nearest")
        axes[row, 0].set_title(f"Python {index}\nRGB")
        for column, label in ((1, "baseline"), (2, "calibrated")):
            depth_artist = axes[row, column].imshow(
                case["predictions"][label],
                cmap="viridis", norm=norm, interpolation="nearest",
            )
            axes[row, column].set_title(f"{label.capitalize()} depth")
        for column, label in ((3, "baseline"), (4, "calibrated")):
            axes[row, column].imshow(
                case["rendered"][label], interpolation="nearest"
            )
            axes[row, column].set_title(f"{label.capitalize()} blur")
        for ax in axes[row]:
            ax.set_axis_off()

    fig.colorbar(
        depth_artist, ax=list(axes[:, 1:3].ravel()),
        location="bottom", shrink=0.8, pad=0.02, extend="max",
        label="Depth (m); shared display scale, not application normalization",
    )
    fig.suptitle(
        "Depth-aware background blur | Sharp <= 2.0 m | "
        "Transition 2.0–2.5 m | Gaussian sigma = 8 px",
        fontsize=13,
    )
    for extension in ("png", "pdf"):
        name = f"application_comparison.{extension}"
        fig.savefig(
            OUT / name, dpi=220, bbox_inches="tight", facecolor="white"
        )
        artifacts.append(name)
    plt.close(fig)

    for name, path in watched.items():
        require(
            sha256_file(path) == initial_hashes[name],
            f"Source/input changed during rendering: {name}",
        )

    def provenance(paths, prefix):
        return {
            name: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": initial_hashes[f"{prefix}:{name}"],
            }
            for name, path in paths.items()
        }

    record = {
        "status": "complete",
        "visual_review": "pending",
        "application": "fixed_metric_depth_background_blur",
        "case_indices": list(CASE_IDS),
        "selection": "Reuse the original fixed preview indices.",
        "scale": scale,
        "parameters": {
            "sharp_limit_m": SHARP_LIMIT_M,
            "transition_width_m": TRANSITION_M,
            "gaussian_sigma_pixels": BLUR_SIGMA_PX,
            "gaussian_truncate": BLUR_TRUNCATE,
            "gaussian_boundary_mode": "reflect",
            "blur_weight": "t*t*(3-2*t), t=clip((depth-2.0)/0.5,0,1)",
            "same_renderer_and_parameters_for_both_methods": True,
        },
        "processing": (
            "Full 480x640 RGB; raw positive depth or frozen-scale depth; "
            "no GT mask, evaluation crop or depth clipping in the effect. "
            "One shared blurred RGB per image, blended in display RGB space."
        ),
        "interpretation": (
            "This is an application demonstration, not a second improvement "
            "or a quantitative application-quality evaluation. Less blur does "
            "not establish better quality. This simple blend is not physical "
            "lens defocus and may produce edge color bleeding."
        ),
        "cases": records,
        "ground_truth_depth_read": False,
        "model_loaded": False,
        "scale_refitted": False,
        "gpu_used": False,
        "png_readback_passed": True,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pillow_version": PIL.__version__,
        "matplotlib_version": matplotlib.__version__,
        "source_files": provenance(source_paths, "source"),
        "input_records": provenance(input_paths, "input"),
        "artifacts_sha256": {
            name: sha256_file(OUT / name) for name in artifacts
        },
    }
    write_json(OUT / "application_info.json", record)

    print("Application rendering and PNG readback: PASS")
    print("Frozen scale:", repr(scale))
    for row in records:
        print(
            "Python", row["python_index"],
            "| changed rendering fraction:",
            row["fraction_pixels_with_changed_rendering"],
        )
    print("No GT depth read; no model loaded; no scale refitted.")
    print("Visual review is still required.")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
