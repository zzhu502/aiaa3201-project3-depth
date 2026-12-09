"""Post-process a single shot using the original per-frame DAV2 predictions."""

import cv2
import numpy as np


PREV_WEIGHT = np.float32(0.35)
FB_THRESHOLD = 1.5
MIN_OUTLIER = 0.025
MAX_DISAGREEMENT = 0.015
FLOW = dict(pyr_scale=0.5, levels=4, winsize=21, iterations=3, poly_n=7,
            poly_sigma=1.5, flags=0)


def flow_pair(previous, current):
    return (
        cv2.calcOpticalFlowFarneback(previous, current, None, **FLOW),
        cv2.calcOpticalFlowFarneback(current, previous, None, **FLOW),
    )


def remap(values, locations):
    return cv2.remap(values, np.ascontiguousarray(locations), None, cv2.INTER_LINEAR)


def direction_terms(source, target, forward, backward, grid):
    locations = grid + backward
    x, y = np.moveaxis(locations, -1, 0)
    height, width = target.shape
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    cycle = backward + remap(forward, locations)
    error = np.hypot(cycle[..., 0], cycle[..., 1])
    confidence = np.where(inside, np.maximum(0.0, 1.0 - error / FB_THRESHOLD), 0.0)
    return remap(source, locations) - target, confidence


def three_frame_fusion(current, past, future):
    past_delta, past_weight = past
    future_delta, future_weight = future
    past_gated = current + past_weight * (PREV_WEIGHT * past_delta)
    future_gated = current + future_weight * (PREV_WEIGHT * future_delta)
    return current + np.float32(0.5) * ((past_gated - current) + (future_gated - current))


def selective_correction(current, past, future, span):
    past_delta, past_weight = past
    future_delta, future_weight = future
    selected = (
        (past_delta * future_delta > 0)
        & (np.minimum(np.abs(past_delta), np.abs(future_delta)) >= MIN_OUTLIER * span)
        & (np.abs(past_delta - future_delta) <= MAX_DISAGREEMENT * span)
    )
    confidence = np.minimum(past_weight, future_weight) * selected
    return current + confidence * ((PREV_WEIGHT / 2) * (past_delta + future_delta))


def process_video(rgb, depth, direction, span):
    """Run A (three-frame FB fusion) or D (selective outlier correction)."""
    if direction not in ("A", "D"):
        raise ValueError("Expected direction A or D.")
    if depth.ndim != 3 or len(depth) < 3 or rgb.shape != (*depth.shape, 3):
        raise ValueError("Expected matched RGB and depth sequences of at least three frames.")
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Expected a positive finite baseline depth span.")
    y, x = np.indices(depth.shape[1:], dtype=np.float32)
    grid = np.stack((x, y), axis=-1)
    result = depth.copy()
    previous_gray = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY)
    previous_terms = None
    for i in range(1, len(depth)):
        gray = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY)
        forward, backward = flow_pair(previous_gray, gray)
        past = direction_terms(depth[i - 1], depth[i], forward, backward, grid)
        if previous_terms is not None:
            current = depth[i - 1]
            future = direction_terms(depth[i], current, backward, forward, grid)
            if direction == "A":
                result[i - 1] = three_frame_fusion(current, previous_terms, future)
            else:
                result[i - 1] = selective_correction(current, previous_terms, future, span)
        previous_gray, previous_terms = gray, past
    if direction == "A":
        delta, confidence = previous_terms
        result[-1] = depth[-1] + confidence * (PREV_WEIGHT * delta)
    return result
