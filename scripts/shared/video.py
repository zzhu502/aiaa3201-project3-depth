"""Frame selection, resizing and input identities shared by both video methods."""
from importlib import metadata
import json

import cv2
import numpy as np

from scripts.shared.files import ROOT, sha256_file, staged_directory

VIDEO_DIR = (
    ROOT / "third_party" / "Video-Depth-Anything"
    / "assets" / "example_videos"
)
PROTOCOL = ROOT / "scripts/shared/video_protocol.md"

MAX_FRAMES = 100
MAX_RES = 640
INPUT_SIZE = 518

CLIPS = {
    "davis_rollercoaster": {
        "sha256": (
            "7268cbecd9806a1e90a416de50dc02e50b4"
            "ae01428d5971837cf679dd0c87cb8"
        ),
        "selected_frames": 70,
        "fps": 24.0,
    },
    "Tokyo-Walk_rgb": {
        "sha256": (
            "097f16c33dd8c8d1d2a24d9ea31a90b76"
            "bd0ee324b958a47385183e3547a63a8"
        ),
        "selected_frames": 100,
        "fps": 15.0,
    },
}


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def read_clip(video, expected):
    """Decode up to 100 consecutive frames; return working BGR images."""
    cap = cv2.VideoCapture(str(video))
    frames = []
    original_shape = None
    reached_end = False
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open the source video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        backend = cap.getBackendName()
        if not np.isfinite(fps) or not np.isclose(fps, expected["fps"]):
            raise ValueError("Source FPS differs from the verified clip.")

        for _ in range(MAX_FRAMES):
            ok, bgr = cap.read()
            if not ok:
                reached_end = True
                break
            if original_shape is None:
                original_shape = list(bgr.shape)
            if list(bgr.shape) != original_shape:
                raise ValueError("Frame dimensions changed within the clip.")

            height, width = bgr.shape[:2]
            scale = min(1.0, MAX_RES / max(height, width))
            size = (round(width * scale), round(height * scale))
            if size != (width, height):
                bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
            frames.append(bgr)
    finally:
        cap.release()

    if len(frames) != expected["selected_frames"]:
        raise ValueError(
            f"Selected {len(frames)} frames; "
            f"expected {expected['selected_frames']}. Stop without padding."
        )
    return np.stack(frames, axis=0), {
        "source_fps": fps,
        "source_reported_frames": reported_count,
        "selected_frames": len(frames),
        "decoder_reached_end": reached_end,
        "decoder_backend": backend,
        "original_shape_hwc": original_shape,
    }


def save_predictions(destination, depths, info):
    with staged_directory(destination) as out:
        path = out / "relative_depth.npz"
        np.savez_compressed(path, depths=depths)
        info["output_sha256"] = {path.name: sha256_file(path)}
        (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
