"""Measure a complete serial RGB-to-RGB pipeline on the frozen development panel."""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import h5py
import numpy as np
import torch

from scripts.part3.engine import PureTRTBackend
from scripts.part3.render import DeviceBlur
from scripts.shared.blur import BLUR_SIGMA_PX, BLUR_TRUNCATE, blur_weight, composite, make_blurred_rgb
from scripts.shared.files import ROOT, read_json
from scripts.shared.nyu_data import DATA_PATH, read_rgb


def cpu_blur(rgb, depth, implementation):
    if implementation == "SciPy":
        blurred = make_blurred_rgb(rgb)
    else:
        blurred = cv2.sepFilter2D(rgb, cv2.CV_32F, OPENCV_KERNEL, OPENCV_KERNEL,
                                  borderType=cv2.BORDER_REFLECT)
    return composite(rgb, blurred, blur_weight(depth))


RADIUS = int(BLUR_SIGMA_PX * BLUR_TRUNCATE + 0.5)
OPENCV_KERNEL = cv2.getGaussianKernel(2 * RADIUS + 1, BLUR_SIGMA_PX, cv2.CV_32F)


class Pipeline:
    def __init__(self, name, net):
        self.model, self.implementation = name.split("_")
        self.net = net
        self.device = DeviceBlur(net) if self.implementation == "GPU" else None

    def __call__(self, rgb):
        if self.device:
            return self.device(rgb)
        return cpu_blur(rgb, self.net(rgb), self.implementation)

    def profile(self, rgb):
        start = time.perf_counter_ns()
        if self.device:
            self.net.enqueue(rgb)
            self.net.stream.synchronize()
            split = time.perf_counter_ns()
            output = self.device.finish()
        else:
            depth = self.net(rgb)
            split = time.perf_counter_ns()
            output = cpu_blur(rgb, depth, self.implementation)
        stop = time.perf_counter_ns()
        return output, (split - start) / 1e6, (stop - split) / 1e6


def memory_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1024**2


def memory(pipe, images, empty):
    for rgb in list(images.values())[:8]:
        pipe(rgb)
    torch.cuda.synchronize()
    samples = [memory_mib()]
    done = threading.Event()

    def poll():
        while not done.is_set():
            samples.append(memory_mib())
            done.wait(.002)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    try:
        for _ in range(2):
            for rgb in images.values():
                pipe(rgb)
        torch.cuda.synchronize()
    finally:
        done.set()
        sampler.join()
    samples.append(memory_mib())
    return {"empty_mib": empty, "absolute_mib": max(samples), "increment_mib": max(samples) - empty,
            "samples": len(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("N0_SciPy", "D0_SciPy", "D0_OpenCV", "D0_GPU", "C0_GPU"), required=True)
    parser.add_argument("--plan", type=Path, help="Engine for the requested TensorRT arm")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--panel", type=Path, default=ROOT / "scripts/part3/panel.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON timing record")
    args = parser.parse_args()
    if args.output.exists() or (args.arm != "N0_SciPy" and not args.plan):
        parser.error("Choose a new output file and supply --plan for TensorRT arms")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with h5py.File(args.data, "r") as ds:
        images = {}
        for row in read_json(args.panel):
            rgb = read_rgb(ds, row["id"])
            if hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]:
                raise ValueError(f"Development RGB differs at {row['id']}")
            images[row["id"]] = rgb
    torch.cuda.init()
    with torch.inference_mode():
        empty = memory_mib()
        if args.arm == "N0_SciPy":
            from scripts.shared.unidepth import NativeInferBackend
            net = NativeInferBackend()
        else:
            net = PureTRTBackend(args.plan)
        pipe = Pipeline(args.arm, net)
        times, stages, blocks = [], [], []
        ids = list(images)
        for cycle in range(5):
            for idx in ids[:8]:
                pipe(images[idx])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for idx in np.roll(ids, cycle * 5):
                rgb = images[idx]
                before = time.perf_counter_ns()
                pipe(rgb)
                times.append((time.perf_counter_ns() - before) / 1e6)
            blocks.append((time.perf_counter_ns() - start) / 1e6)
            for idx in ids:
                _, depth_ms, render_ms = pipe.profile(images[idx])
                stages.append((depth_ms, render_ms))
        peak = memory(pipe, images, empty)
    record = {"arm": args.arm, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "input_hw": [480, 640], "frames": len(times), "times_ms": times, "block_ms": blocks,
              "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
              "serial_fps": 1000 * len(times) / sum(blocks), "memory": peak,
              "mean_depth_and_render_ms": np.mean(stages, axis=0).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
    print(f"{args.arm}: {record['serial_fps']:.1f} FPS, P95 {record['p95_ms']:.2f} ms")


if __name__ == "__main__":
    main()
