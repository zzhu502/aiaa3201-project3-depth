"""Measure host RGB to host metric depth, or check the N0-single control on development RGB."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
import torch

from scripts.part3.depth_results import ARMS, EVIDENCE, PANEL, ROUNDS, depth_summary
from scripts.part3.engine import PureTRTBackend
from scripts.shared.files import read_json, sha256_file, staged_directory
from scripts.shared.nyu_data import DATA_PATH, read_rgb
from scripts.shared.unidepth import NativeDepthOnlyBackend, NativeInferBackend


class TimedTRTDepth(PureTRTBackend):
    def __call__(self, rgb):
        self.enqueue(rgb)
        # The original depth-only benchmark synchronized before the host copy.
        self.stream.synchronize()
        return self.read_depth()


def depth_hash(depth):
    if (depth.shape != (480, 640) or depth.dtype != np.float32 or not depth.flags.c_contiguous
            or not np.isfinite(depth).all() or np.any(depth <= 0)):
        raise ValueError("Expected a contiguous, positive float32 metric depth map")
    return hashlib.sha256(depth.tobytes()).hexdigest()


def check_parity(dataset, out):
    archived = read_json(EVIDENCE / "n0_single_check.json")["n0_single_sha256"]
    if len(archived) != 604:
        raise ValueError("Expected the registered 604-image development panel")
    native, single = NativeInferBackend(), NativeDepthOnlyBackend()
    rows = []
    for key, reference in archived.items():
        rgb = read_rgb(dataset, int(key))
        baseline, candidate = native(rgb), single(rgb)
        native_sha, candidate_sha = depth_hash(baseline), depth_hash(candidate)
        rows.append({"id": int(key), "native_sha256": native_sha, "single_sha256": candidate_sha,
                     "match": native_sha == candidate_sha, "matches_archive": candidate_sha == reference,
                     "max_abs_m": float(np.max(np.abs(baseline - candidate)))})
    write_rows(out / "parity.csv", rows)
    return {"images": len(rows), "bitwise_equal": sum(r["match"] for r in rows),
            "single_matches_archive": sum(r["matches_archive"] for r in rows),
            "max_abs_m": max(r["max_abs_m"] for r in rows)}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_rotations(models, images, panel, synchronize):
    ids = list(images)
    scenes = {p["id"]: p["scene"] for p in panel}
    rows = []
    for cycle in range(ROUNDS):
        for slot, arm in enumerate(np.roll(ARMS, cycle).tolist()):
            model = models[arm]
            for idx in ids[:8]:
                model(images[idx])
            for idx in np.roll(ids, cycle * 5).tolist():
                rgb = images[idx]
                synchronize()
                start = time.perf_counter_ns()
                depth = model(rgb)
                synchronize()
                stop = time.perf_counter_ns()
                rows.append({"session": "rotated", "method": arm, "round": cycle, "id": idx,
                             "scene": scenes[idx], "order": slot, "start_ns": start, "stop_ns": stop,
                             "ms": (stop - start) / 1e6, "depth_sha256": depth_hash(depth)})
    return rows


def measure(dataset, d0_plan, c0_plan, out):
    import tensorrt as trt

    plan_hashes = {}
    for mode, plan in (("d0", d0_plan), ("c0", c0_plan)):
        plan_hashes[mode] = sha256_file(plan)
        receipt_path = plan.with_name("build.json")
        if receipt_path.is_file():
            receipt = read_json(receipt_path)
            if receipt["mode"] != mode or receipt["build"]["plan_sha256"] != plan_hashes[mode]:
                raise ValueError(f"The {mode.upper()} plan differs from its build record")
    if plan_hashes["d0"] == plan_hashes["c0"]:
        raise ValueError("D0 and C0 require different native-grid and smaller-grid engines")
    panel = read_json(PANEL)
    images = {}
    for p in panel:
        rgb = read_rgb(dataset, p["id"])
        if hashlib.sha256(rgb.tobytes()).hexdigest() != p["rgb_sha256"]:
            raise ValueError(f"Development image differs at ID {p['id']}")
        images[p["id"]] = rgb
    make_model = {"N0": NativeInferBackend, "N0-single": NativeDepthOnlyBackend,
                  "L0": lambda: NativeInferBackend(resolution_level=0),
                  "D0": lambda: TimedTRTDepth(d0_plan), "C0": lambda: TimedTRTDepth(c0_plan)}
    models = {}
    for arm in ARMS:
        model = models[arm] = make_model[arm]()
        for p in panel[:2]:
            depth_hash(model(images[p["id"]]))
    rows = run_rotations(models, images, panel, torch.cuda.synchronize)
    write_rows(out / "depth_rotated.csv", rows)
    stats = depth_summary(rows, panel)
    first_round = {(r["method"], r["id"]): r["depth_sha256"] for r in rows if r["round"] == 0}
    stats.update({"endpoint": "host uint8 RGB to host float32 metric depth", "frames_per_arm": ROUNDS * len(panel),
                  "native_equals_single_on_panel": all(first_round["N0", i] == first_round["N0-single", i] for i in images),
                  "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "tensorrt": trt.__version__,
                  "d0_plan_sha256": plan_hashes["d0"], "c0_plan_sha256": plan_hashes["c0"]})
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    parity = modes.add_parser("parity", help="Compare native and single-output depth on 604 development images")
    timing = modes.add_parser("time", help="Run the five-arm rotated depth benchmark on 24 development scenes")
    timing.add_argument("--d0-plan", type=Path, required=True)
    timing.add_argument("--c0-plan", type=Path, required=True)
    for mode in (parity, timing):
        mode.add_argument("--data", type=Path, default=DATA_PATH)
        mode.add_argument("--output", type=Path, required=True, help="New directory for the raw CSV and summary")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with staged_directory(args.output) as out, h5py.File(args.data, "r") as dataset, torch.inference_mode():
        if args.mode == "parity":
            stats = check_parity(dataset, out)
            equal = stats["bitwise_equal"] == stats["images"]
        else:
            stats = measure(dataset, args.d0_plan, args.c0_plan, out)
            equal = stats["native_equals_single_on_panel"]
        (out / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, allow_nan=False))
    if not equal:
        raise SystemExit("Native and single-output depth differed. See the per-image CSV before interpreting the timing.")


if __name__ == "__main__":
    main()
