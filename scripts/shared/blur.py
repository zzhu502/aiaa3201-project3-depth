"""CPU reference for Eq. (2), using reflected image boundaries."""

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
