"""CPU-only global metric-scale calibration.

This module performs no file I/O and imports no depth model.
Each fitting image contributes equally to its specified loss.
"""

from dataclasses import dataclass
import math
import struct

import numpy as np

from nyu_metrics import (
    IMAGE_SHAPE,
    EVAL_CROP,
    MIN_DEPTH_M,
    MAX_DEPTH_M,
)


METHODS = ("log_l2", "log_l1", "absrel_unclipped")
CDF_MASS_RTOL = 1e-12
SELECTION_ABSREL_TOL = 1e-6


@dataclass(frozen=True)
class ImageFitData:
    ratios: np.ndarray
    absrel_prefix: np.ndarray
    mean_log_ratio: float
    within_log_variance: float

    @property
    def valid_pixels(self):
        return int(self.ratios.size)

    @property
    def storage_bytes(self):
        return int(self.ratios.nbytes + self.absrel_prefix.nbytes)


def prepare_fit_data(prediction_m, ground_truth_m):
    """Prepare reusable per-image statistics from raw, unclipped depth."""
    prediction = np.asarray(prediction_m)
    ground_truth = np.asarray(ground_truth_m)

    for name, array in (
        ("prediction", prediction),
        ("ground_truth", ground_truth),
    ):
        if array.shape != IMAGE_SHAPE:
            raise ValueError(f"{name} must have shape {IMAGE_SHAPE}.")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name} must contain floating-point depth.")

    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains NaN or Inf.")
    if not (prediction > 0).all():
        raise ValueError("Scale fitting requires strictly positive predictions.")

    gt_crop = ground_truth[EVAL_CROP].astype(np.float64, copy=True)
    valid = (
        np.isfinite(gt_crop)
        & (gt_crop > MIN_DEPTH_M)
        & (gt_crop < MAX_DEPTH_M)
    )
    if not valid.any():
        raise ValueError("No valid GT pixels in the course crop.")

    g = gt_crop[valid]
    p = prediction[EVAL_CROP].astype(np.float64, copy=True)[valid]

    # No prediction clipping or per-image scale alignment.
    log_ratio = np.log(g) - np.log(p)
    mean_log_ratio = float(np.mean(log_ratio))
    within_log_variance = float(
        np.mean((log_ratio - mean_log_ratio) ** 2)
    )

    ratios = g / p
    weights = p / g

    if not (
        np.isfinite(ratios).all()
        and (ratios > 0).all()
        and np.isfinite(weights).all()
        and (weights > 0).all()
    ):
        raise ValueError("Nonfinite or nonpositive fitting ratios/weights.")

    order = np.argsort(ratios, kind="stable")
    ratios = ratios[order]

    # This stores cumulative P/G.
    # Division by this image's valid-pixel count is done in the CDF.
    absrel_prefix = np.cumsum(weights[order], dtype=np.float64)
    if not (
        np.isfinite(absrel_prefix[-1])
        and absrel_prefix[-1] > 0
        and math.isfinite(mean_log_ratio)
        and math.isfinite(within_log_variance)
    ):
        raise ValueError("Invalid accumulated fitting statistics.")

    ratios.setflags(write=False)
    absrel_prefix.setflags(write=False)

    return ImageFitData(
        ratios=ratios,
        absrel_prefix=absrel_prefix,
        mean_log_ratio=mean_log_ratio,
        within_log_variance=within_log_variance,
    )


def _checked_items(images):
    items = tuple(images)
    if not items:
        raise ValueError("The fitting image collection is empty.")
    if not all(isinstance(item, ImageFitData) for item in items):
        raise TypeError("Expected ImageFitData objects from prepare_fit_data.")
    return items


def _cdf(items, value, method, side):
    """Return cumulative weight without concatenating image arrays."""
    terms = []
    for item in items:
        position = int(np.searchsorted(item.ratios, value, side=side))
        if method == "log_l1":
            terms.append(position / item.valid_pixels)
        elif position == 0:
            terms.append(0.0)
        else:
            terms.append(
                float(item.absrel_prefix[position - 1])
                / item.valid_pixels
            )
    return math.fsum(terms)


def _float_key(value):
    # Positive finite IEEE-754 doubles have monotonically ordered bit keys.
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _key_float(key):
    return struct.unpack(">d", struct.pack(">Q", key))[0]


def _lower_weighted_median(items, method):
    minimum = min(float(item.ratios[0]) for item in items)
    maximum = max(float(item.ratios[-1]) for item in items)

    if method == "log_l1":
        total = float(len(items))
    else:
        total = math.fsum(
            float(item.absrel_prefix[-1]) / item.valid_pixels
            for item in items
        )

    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid total fitting weight.")

    target = total / 2.0
    tolerance = CDF_MASS_RTOL * total
    threshold = target - tolerance

    # Find the first representable value reaching half the weight,
    # allowing only the declared floating-point mass tolerance.
    # Searching bit keys avoids a depth-grid approximation.
    low = _float_key(minimum)
    high = _float_key(maximum)
    iterations = 0

    while low < high:
        middle = (low + high) // 2
        value = _key_float(middle)
        mass = _cdf(items, value, method, side="right")
        if mass >= threshold:
            high = middle
        else:
            low = middle + 1
        iterations += 1

    value = _key_float(low)
    below = _cdf(items, value, method, side="left")
    at_or_below = _cdf(items, value, method, side="right")

    # A strict CDF jump also confirms that value is an observed ratio.
    if not (below < threshold <= at_or_below):
        raise RuntimeError("Weighted-median CDF verification failed.")

    return value, {
        "solver": "float64_ordered_key_cdf_search",
        "iterations": iterations,
        "total_weight": total,
        "target_weight": target,
        "cdf_mass_rtol": CDF_MASS_RTOL,
        "cdf_mass_tolerance": tolerance,
        "weight_strictly_below": below,
        "weight_at_or_below": at_or_below,
    }


def fit_scale(images, method):
    """Fit one positive scale; never apply it to the stored predictions."""
    if method not in METHODS:
        raise ValueError(f"Unknown fitting method: {method}")
    items = _checked_items(images)

    if method == "log_l2":
        mean_log_ratio = math.fsum(
            item.mean_log_ratio for item in items
        ) / len(items)
        scale = math.exp(mean_log_ratio)
        solver = {
            "solver": "closed_form_image_equal_log_mean",
            "mean_log_ratio": mean_log_ratio,
        }
    else:
        # log is strictly increasing: the weighted median of G/P
        # gives the same theoretical scale as exp(median(log(G/P))).
        scale, solver = _lower_weighted_median(items, method)

    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("Fitted scale must be finite and positive.")

    return {
        "method": method,
        "scale": float(scale),
        "fit_images": len(items),
        "fit_valid_pixels": sum(item.valid_pixels for item in items),
        **solver,
    }


def log_error_decomposition(images, scale):
    """Decompose raw log-MSE for ONE common scale on the given images.

    This is a supplementary diagnostic, not a course metric.
    Do not use a single call to summarize predictions with different
    fold-specific scales.
    """
    items = _checked_items(images)
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive.")

    mean_log_ratio = math.fsum(
        item.mean_log_ratio for item in items
    ) / len(items)
    within = math.fsum(
        item.within_log_variance for item in items
    ) / len(items)
    between = math.fsum(
        (item.mean_log_ratio - mean_log_ratio) ** 2
        for item in items
    ) / len(items)
    bias_squared = (math.log(scale) - mean_log_ratio) ** 2

    return {
        "images": len(items),
        "scale": scale,
        "within_image_log_variance": within,
        "between_image_log_bias_variance": between,
        "global_log_bias_squared": bias_squared,
        "mean_per_image_log_mse": within + between + bias_squared,
    }


def select_method(mean_metrics):
    """Apply the predeclared selection rule to out-of-fold metrics."""
    for method in METHODS:
        metrics = mean_metrics[method]
        values = [float(metrics[k]) for k in ("abs_rel", "rmse_m", "delta1")]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite validation metrics: {method}")
        if values[0] < 0 or values[1] < 0 or not 0 <= values[2] <= 1:
            raise ValueError(f"Invalid validation metrics: {method}")

    minimum = min(float(mean_metrics[m]["abs_rel"]) for m in METHODS)
    eligible = [
        method for method in METHODS
        if float(mean_metrics[method]["abs_rel"]) - minimum
        <= SELECTION_ABSREL_TOL
    ]

    return min(
        eligible,
        key=lambda method: (
            float(mean_metrics[method]["rmse_m"]),
            -float(mean_metrics[method]["delta1"]),
            METHODS.index(method),
        ),
    )