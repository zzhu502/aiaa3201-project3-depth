"""Reapply the team's A/B/C/D/F explorations to outputs from Parts 1 and 2."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.explorations.image import refine_depth, render_blur
from scripts.explorations.temporal import process_video
from scripts.shared.files import ROOT, read_json, sha256_file
from scripts.shared.video import CLIPS, VIDEO_DIR, read_clip

FROZEN_B = 0.9428609556447466


def video_output(direction, clip, baseline):
    meta = read_json(baseline / "run_info.json")
    path = baseline / "relative_depth.npz"
    video = VIDEO_DIR / f"{clip}.mp4"
    if sha256_file(path) != meta["output_sha256"][path.name] or sha256_file(video) != CLIPS[clip]["sha256"]:
        raise ValueError("Prediction or source clip differs from its recorded identity")
    frames, _ = read_clip(video, CLIPS[clip])
    rgb = np.ascontiguousarray(frames[..., ::-1])
    if [hashlib.sha256(im.tobytes()).hexdigest() for im in rgb] != meta["working_rgb_sha256"]:
        raise ValueError("Working RGB frames differ from the framewise inference run")
    with np.load(path, allow_pickle=False) as data:
        raw = data["depths"]
    if raw.shape != rgb.shape[:3] or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Expected one float32 relative depth map per frame")
    return process_video(rgb, raw, direction, float(np.ptp(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="direction", required=True)
    for name in "ABCDF":
        sub.add_parser(name)
    for name, choice in sub.choices.items():
        choice.add_argument("--output", required=True, type=Path)
        if name in ("A", "D"):
            choice.add_argument("--clip", choices=CLIPS, default="davis_rollercoaster")
            choice.add_argument("--baseline", type=Path, help="Directory with framewise NPZ and run_info.json")
        else:
            choice.add_argument("--depth", required=True, type=Path)
            if name in ("C", "F"):
                choice.add_argument("--image", required=True, type=Path)
                variants = ("guarded", "guided") if name == "C" else ("half-fallback", "v1")
                choice.add_argument("--variant", choices=variants, default=variants[0])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    name = args.direction
    expected = ".npz" if name in ("A", "D") else ".png" if name == "F" else ".npy"
    if args.output.suffix.lower() != expected or args.output.exists():
        parser.error(f"Choose a new {expected} output file")
    if name in ("A", "D"):
        result = video_output(name, args.clip, args.baseline or ROOT / "outputs/video" / args.clip / "da_v2/baseline")
    else:
        depth = np.load(args.depth, allow_pickle=False)
        if depth.shape != (480, 640) or not np.isfinite(depth).all() or np.any(depth <= 0):
            parser.error("Expected positive 480x640 metric depth")
        if name == "B":
            result = depth.astype(np.float64) * FROZEN_B
        else:
            with Image.open(args.image) as src:
                rgb = np.array(src.convert("RGB"))
            if rgb.shape[:2] != depth.shape:
                parser.error("RGB and depth dimensions differ")
            result = (refine_depth if name == "C" else render_blur)(rgb, depth, args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        if name in ("A", "D"):
            np.savez_compressed(file, depths=result)
        elif name == "F":
            Image.fromarray(result).save(file, format="PNG")
        else:
            np.save(file, result, allow_pickle=False)


if __name__ == "__main__":
    main()
