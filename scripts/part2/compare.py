"""Render verified RGB / DA-V2 / VDA results without running either model."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import cv2
import numpy as np
import matplotlib
import imageio_ffmpeg

from scripts.shared import video as shared
from scripts.shared.files import staged_directory


ROOT = shared.ROOT
METHODS = ("da_v2", "vda")
HEADER = 64
FOOTER = 56
GAP = 8


def colorize(depth, low, high):
    """Create display colors; do not modify the floating-point prediction."""
    normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
    return matplotlib.colormaps["inferno"](normalized, bytes=True)[..., :3]


def put_text(image, text, x, y, size=0.55, thickness=1):
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
        size, (30, 30, 30), thickness, cv2.LINE_AA,
    )


def compose_frame(rgb, da_depth, vda_depth, ranges, index, count, fps):
    height, width = rgb.shape[:2]
    canvas = np.full(
        (HEADER + height + FOOTER, 3 * width + 2 * GAP, 3),
        245, dtype=np.uint8,
    )
    starts = [0, width + GAP, 2 * (width + GAP)]
    panels = [
        rgb,
        colorize(da_depth, *ranges["da_v2"]),
        colorize(vda_depth, *ranges["vda"]),
    ]
    titles = ["RGB", "DA-V2 Small | frame-wise", "VDA Small | offline"]
    subtitles = [
        f"Frame {index:03d}/{count - 1:03d} | t={index / fps:.3f}s | {fps:g} FPS",
        "FP32 | relative depth",
        "FP16 | relative depth",
    ]
    for x, panel, title, subtitle in zip(starts, panels, titles, subtitles):
        canvas[HEADER:HEADER + height, x:x + width] = panel
        put_text(canvas, title, x + 12, 26, size=0.72, thickness=2)
        put_text(canvas, subtitle, x + 12, 51)

    bottom = HEADER + height
    put_text(canvas, "Same source frames; no temporal resampling", 12, bottom + 22)
    put_text(canvas, "Independent relative scales; not meters", 12, bottom + 45)

    gradient = np.linspace(0.0, 1.0, width - 24, dtype=np.float32)
    bar = matplotlib.colormaps["inferno"](gradient, bytes=True)[..., :3]
    for method, x in zip(METHODS, starts[1:]):
        canvas[bottom + 10:bottom + 22, x + 12:x + width - 12] = bar[None]
        low, high = ranges[method]
        put_text(
            canvas, f"Fixed full-clip range: {low:.4f} to {high:.4f}",
            x + 12, bottom + 45,
        )
    return canvas


def verify_encoded_video(path, count, fps, size):
    """Read the saved video back and check all decoded frames."""
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not reopen the encoded comparison video.")
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (size[1], size[0]):
                raise ValueError("Encoded frame dimensions changed.")
            decoded += 1
            if decoded > count:
                raise ValueError("Encoded video contains extra frames.")
    finally:
        cap.release()
    if decoded != count or not np.isclose(reported_fps, fps):
        raise ValueError("Encoded video frame count or FPS does not match.")
    return {
        "decoded_frames": decoded,
        "reported_frames": reported_count,
        "reported_fps": reported_fps,
        "frame_size_wh": list(size),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Render the two formal baselines with fixed clip-wide ranges."
    )
    parser.add_argument(
        "--clip", choices=tuple(shared.CLIPS), default="davis_rollercoaster"
    )
    args = parser.parse_args()
    base = ROOT / "outputs" / "video" / args.clip
    out = base / "comparison"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")

    expected = shared.CLIPS[args.clip]
    video = shared.VIDEO_DIR / f"{args.clip}.mp4"
    source_hashes = {
        video.relative_to(ROOT).as_posix(): shared.sha256_file(video)
    }
    if source_hashes[video.relative_to(ROOT).as_posix()] != expected["sha256"]:
        raise ValueError("Source video SHA256 differs from the verified clip.")

    infos, predictions, ranges = {}, {}, {}
    for method in METHODS:
        folder = base / method / "baseline"
        info_path = folder / "run_info.json"
        depth_path = folder / "relative_depth.npz"
        info = json.loads(info_path.read_text(encoding="utf-8-sig"))
        depth_hash = shared.sha256_file(depth_path)
        if depth_hash != info["output_sha256"]["relative_depth.npz"]:
            raise ValueError(f"Prediction hash mismatch: {method}")
        with np.load(depth_path, allow_pickle=False) as archive:
            depths = archive["depths"].copy()
        if depths.dtype != np.float32 or not np.isfinite(depths).all():
            raise ValueError(f"Unexpected prediction type or values: {method}")
        if list(depths.shape) != info["prediction_shape_thw"]:
            raise ValueError(f"Prediction shape differs from its record: {method}")

        low, high = float(depths.min()), float(depths.max())
        visualization = info["visualization"]
        if (
            high <= low
            or visualization["cmap"] != "inferno"
            or visualization["scope"] != "fixed over the full selected clip"
            or visualization["vmin"] != low
            or visualization["vmax"] != high
        ):
            raise ValueError(f"Full-clip display range check failed: {method}")
        depths.setflags(write=False)
        infos[method], predictions[method], ranges[method] = info, depths, (low, high)
        source_hashes[info_path.relative_to(ROOT).as_posix()] = shared.sha256_file(info_path)
        source_hashes[depth_path.relative_to(ROOT).as_posix()] = depth_hash

    frames_bgr, source_info = shared.read_clip(video, expected)
    frames_rgb = np.stack([
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr
    ])
    del frames_bgr
    count, height, width, _ = frames_rgb.shape
    fps = source_info["source_fps"]
    rgb_hashes = [
        hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames_rgb
    ]
    checks = {
        "video_sha256": expected["sha256"],
        "selected_frames": count,
        "source_fps": fps,
        "frame_indices_python": list(range(count)),
        "working_shape_thwc": list(frames_rgb.shape),
        "working_rgb_sha256": rgb_hashes,
        "max_res": shared.MAX_RES,
        "input_size": shared.INPUT_SIZE,
    }
    for method in METHODS:
        for name, value in checks.items():
            if infos[method][name] != value:
                raise ValueError(f"Input mismatch: {method}, {name}")
        if predictions[method].shape != (count, height, width):
            raise ValueError(f"Prediction and RGB dimensions differ: {method}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_version = subprocess.run(
        [ffmpeg_exe, "-version"], capture_output=True, text=True, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout.splitlines()[0]
    size = (3 * width + 2 * GAP, HEADER + height + FOOTER)
    if size[0] % 16 or size[1] % 16:
        raise ValueError("Canvas must align to 16 pixels; do not resize predictions.")
    preview_indices = [0, count // 2, count - 1]
    preview_frames = []

    print("Source arrays, input frames and fixed ranges: PASS")
    print("Clip / frames / FPS:", args.clip, count, fps)
    print("DA-V2 fixed range:", ranges["da_v2"])
    print("VDA fixed range:", ranges["vda"])
    print("Output video size (W, H):", size)
    print("Rendering only; no model inference.", flush=True)

    with staged_directory(out) as stage:
        video_path = stage / "comparison.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(video_path), size, fps=fps,
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
            codec="libx264", quality=None, macro_block_size=16,
            output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
        )
        try:
            writer.send(None)
            for index, rgb in enumerate(frames_rgb):
                canvas = compose_frame(
                    rgb, predictions["da_v2"][index], predictions["vda"][index],
                    ranges, index, count, fps,
                )
                writer.send(canvas.tobytes())
                if index in preview_indices:
                    preview_frames.append(canvas)
                if (index + 1) % 20 == 0 or index + 1 == count:
                    print(f"Rendered {index + 1}/{count}", flush=True)
        finally:
            writer.close()

        encoded_check = verify_encoded_video(video_path, count, fps, size)
        preview = np.concatenate(preview_frames, axis=0)
        if not cv2.imwrite(
            str(stage / "preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
        ):
            raise RuntimeError("Could not save the PNG preview.")

        if not all(
            shared.sha256_file(ROOT / path) == digest
            for path, digest in source_hashes.items()
        ):
            raise RuntimeError("A source file changed during rendering.")

        info = {
            "purpose": "qualitative_RGB_DA_V2_VDA_comparison",
            "paths_relative_to": "project root",
            "clip": args.clip,
            "source_sha256": source_hashes,
            "script_sha256": shared.sha256_file(Path(__file__)),
            "shared_input_code_sha256": shared.sha256_file(Path(shared.__file__)),
            "protocol_sha256": shared.sha256_file(shared.PROTOCOL),
            "selected_frames": count, "frame_indices_python": list(range(count)),
            "source_fps": fps, "output_fps": fps,
            "duration_frames_over_fps_seconds": count / fps,
            "working_rgb_sha256": rgb_hashes,
            "all_inputs_match_both_baselines": True,
            "source_files_unchanged_after_render": True,
            "model_inference_performed": False,
            "layout": {
                "columns": ["RGB", "DA-V2 Small", "VDA Small"],
                "panel_size_wh": [width, height], "canvas_size_wh": list(size),
                "header": HEADER, "footer": FOOTER, "gap": GAP,
            },
            "normalization": {
                "scope": "one fixed min/max per method over the full selected clip",
                "ranges": ranges, "cmap": "inferno", "per_frame_normalization": False,
                "shared_metric_scale": False,
            },
            "preview_frame_indices": preview_indices,
            "encoding": {
                "codec": "libx264", "pixel_format": "yuv420p",
                "crf": 18, "preset": "medium", "audio": False,
                "ffmpeg_version": ffmpeg_version,
                "ffmpeg_executable_sha256": shared.sha256_file(Path(ffmpeg_exe)),
            },
            "readback_check": encoded_check,
            "versions": {
                "opencv": cv2.__version__, "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "imageio_ffmpeg": imageio_ffmpeg.__version__,
            },
            "output_sha256": {
                name: shared.sha256_file(stage / name)
                for name in ("comparison.mp4", "preview.png")
            },
        }
        with (stage / "render_info.json").open("x", encoding="utf-8") as file:
            json.dump(info, file, indent=2, ensure_ascii=False)

    print("Encoded video readback:", encoded_check)
    print("Source files unchanged: PASS")
    print("Saved: comparison.mp4, preview.png, render_info.json")
    print("Saved to:", out)


if __name__ == "__main__":
    main()
