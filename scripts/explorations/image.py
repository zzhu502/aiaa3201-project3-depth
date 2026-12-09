"""C: RGB-guided log-depth refinement. F: depth-weighted background blur."""

from functools import partial

import cv2
import numpy as np


C_RADIUS = 3
C_GUIDE_EPSILON = 0.02**2
C_SUPPORT_LOG_RANGE = np.log(1.10)
F_THRESHOLD_M = 2.0
F_TRANSITION_M = 1.0
F_SIGMA_PX = 6.0
F_FALLBACK_STRENGTH = 0.32
F_FALLBACK_FACTOR = 2


def refine_depth(rgb, depth, variant="guarded"):
    if variant not in ("guarded", "guided"):
        raise ValueError("Expected C variant guarded or guided.")
    log_depth = np.log(depth)
    size = 2 * C_RADIUS + 1
    average = partial(cv2.boxFilter, ddepth=-1, ksize=(size, size))
    mean_depth = average(log_depth)
    guide = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
    mean_guide = average(guide)
    variance = np.maximum(average(guide * guide) - mean_guide**2, 0)
    covariance = average(guide * log_depth) - mean_guide * mean_depth
    slope = covariance / (variance + C_GUIDE_EPSILON)
    result = average(slope) * guide + average(mean_depth - slope * mean_guide)
    if variant == "guarded":
        kernel = np.ones((size, size), np.uint8)
        depth_range = cv2.dilate(log_depth, kernel) - cv2.erode(log_depth, kernel)
        support = np.clip(depth_range / C_SUPPORT_LOG_RANGE, 0, 1)
        result = log_depth + support * (result - log_depth)
    return np.exp(result).astype(np.float32, copy=False)


def gaussian(image):
    return cv2.GaussianBlur(image, (0, 0), F_SIGMA_PX)


def half_gaussian(image):
    height, width = image.shape[:2]
    factor = F_FALLBACK_FACTOR
    size = ((width + factor - 1) // factor, (height + factor - 1) // factor)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), F_SIGMA_PX / factor)
    return cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)


def composite(pixels, delta, weights):
    channels = cv2.merge((weights, weights, weights))
    return cv2.add(pixels, cv2.multiply(channels, delta), dtype=cv2.CV_8U)


def render_blur(rgb, depth, variant="half-fallback"):
    if variant not in ("v1", "half-fallback"):
        raise ValueError("Expected F variant v1 or half-fallback.")
    alpha = np.clip((depth.astype(np.float32) - F_THRESHOLD_M) / F_TRANSITION_M, 0, 1)
    if not cv2.countNonZero(alpha):
        return rgb.copy()

    pixels = rgb.astype(np.float32)
    weights = cv2.merge((alpha, alpha, alpha))
    mass = gaussian(alpha)
    delta = gaussian(cv2.multiply(pixels, weights))
    cv2.divide(delta, cv2.merge((mass, mass, mass)), dst=delta)
    cv2.copyTo(pixels, cv2.compare(mass, 1e-6, cv2.CMP_LE), delta)
    cv2.subtract(delta, pixels, dst=delta)
    primary = composite(pixels, delta, alpha)
    if variant == "v1" or np.all(alpha == 1):
        return primary

    ordinary_delta = cv2.subtract(half_gaussian(rgb), rgb, dtype=cv2.CV_32F)
    fallback = composite(pixels, ordinary_delta, alpha)
    share = cv2.pow(cv2.subtract(1.0, mass), 1) * F_FALLBACK_STRENGTH
    primary_float = primary.astype(np.float32)
    return composite(primary_float, cv2.subtract(fallback.astype(np.float32), primary_float), share)
