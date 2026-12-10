"""Per-image NYU depth metrics under the course evaluation protocol.

Inputs must be full-resolution floating-point depth maps in meters.
This module does not load models, resize predictions, or write files.
"""

import numpy as np


IMAGE_SHAPE = (480, 640)
EVAL_CROP = (slice(45, 471), slice(41, 601))
MIN_DEPTH_M = 0.001
MAX_DEPTH_M = 10.0
DELTA1_THRESHOLD = 1.25


def evaluate_nyu_depth(
    prediction_m: np.ndarray,
    ground_truth_m: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate one image without changing either input array."""

    prediction = np.asarray(prediction_m)
    ground_truth = np.asarray(ground_truth_m)

    for name, array in (
        ("prediction", prediction),
        ("ground_truth", ground_truth),
    ):
        if array.shape != IMAGE_SHAPE:
            raise ValueError(
                f"{name} must have shape {IMAGE_SHAPE}; "
                f"received {array.shape}"
            )

        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(
                f"{name} must contain floating-point depth in meters; "
                f"received dtype {array.dtype}"
            )

    # Invalid predictions indicate a failed prediction, not pixels to omit.
    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains NaN or Inf.")

    # Float64 is used for evaluation; the original arrays remain unchanged.
    prediction_crop = prediction[EVAL_CROP].astype(
        np.float64, copy=True
    )
    ground_truth_crop = ground_truth[EVAL_CROP].astype(
        np.float64, copy=True
    )

    # The evaluation mask depends only on the ground truth.
    valid_gt = (
        np.isfinite(ground_truth_crop)
        & (ground_truth_crop > MIN_DEPTH_M)
        & (ground_truth_crop < MAX_DEPTH_M)
    )

    valid_count = int(np.count_nonzero(valid_gt))
    if valid_count == 0:
        raise ValueError("No valid ground-truth pixels in the course crop.")

    gt = ground_truth_crop[valid_gt]
    pred_raw = prediction_crop[valid_gt]

    # Count clipping only within the actual evaluation region.
    clipped_low = int(np.count_nonzero(pred_raw < MIN_DEPTH_M))
    clipped_high = int(np.count_nonzero(pred_raw > MAX_DEPTH_M))

    pred = np.clip(pred_raw, MIN_DEPTH_M, MAX_DEPTH_M)

    error = pred - gt
    absolute_error = np.abs(error)
    depth_ratio = np.maximum(pred / gt, gt / pred)

    return {
        "gt_valid_pixels": valid_count,
        "crop_pixels": int(valid_gt.size),
        "clipped_low_pixels": clipped_low,
        "clipped_high_pixels": clipped_high,
        "abs_rel": float(np.mean(absolute_error / gt)),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "delta1": float(np.mean(depth_ratio < DELTA1_THRESHOLD)),
    }