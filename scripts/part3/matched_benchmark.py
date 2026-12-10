"""Run the four native-grid RGB-to-RGB controls in independent CUDA processes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZipFile

import cv2
import h5py
import numpy as np
import torch

from scripts.part3.benchmark import Pipeline, cpu_blur, memory, memory_mib
from scripts.part3.engine import PureTRTBackend, host_rgb_tensor
from scripts.shared.files import ASSET_ROOT, ROOT, read_json, sha256_file
from scripts.shared.nyu_data import DATA_PATH, read_rgb
from scripts.shared.unidepth import NativeDepthOnlyBackend


HERE = Path(__file__).resolve().parent
PROTOCOL = read_json(HERE / "matched_protocol.json")
ARMS = PROTOCOL["arms"]


class NativeDeviceDepth(NativeDepthOnlyBackend):
    """Keep raw RGB for the renderer and run the original single-output forward on the same stream."""

    def __init__(self):
        super().__init__()
        self.x = torch.empty((1, 3, 480, 640), device="cuda", dtype=torch.float32)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())

    def enqueue(self, rgb):
        host = host_rgb_tensor(rgb)
        with torch.cuda.stream(self.stream):
            self.x.copy_(host)
            self.y = self.predict_device_rgb(self.x)

    def read_depth(self):
        with torch.cuda.stream(self.stream):
            return self.y[0, 0].cpu().numpy()

    def __call__(self, rgb):
        self.enqueue(rgb)
        return self.read_depth()


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def panels():
    with ZipFile(ASSET_ROOT / "evidence/measurements.zip") as archive:
        freeze = json.loads(archive.read("freeze.json"))
        d0 = {r["id"]: r for r in json.loads(archive.read("quality.json"))["quality"]
              if r["method"] == "D0_GPU"}
    native = read_json(ASSET_ROOT / "evidence/n0_single_check.json")["n0_single_sha256"]
    return freeze["timing"], [(i, d0[i]["scene"], native[str(i)], d0[i]["depth_sha256"])
                              for i in freeze["quality_ids"]]


def check_fidelity(pipes, data, panel):
    rows = []
    with h5py.File(data, "r") as ds:
        for idx, scene, native_ref, d0_ref in panel:
            rgb = read_rgb(ds, idx)
            for backend, frozen in (("N0-single", native_ref), ("D0", d0_ref)):
                pipe = pipes[backend + "_GPU"]
                image = pipe(rgb)
                depth = pipe.net.read_depth()
                ref = cpu_blur(rgb, depth, "SciPy")
                diff = np.abs(image.astype(np.int16) - ref)
                rows.append({"id": idx, "scene": scene, "backend": backend, "depth": digest(depth),
                             "archive_depth": frozen, "gpu": digest(image), "scipy": digest(ref),
                             "maximum_dn": int(diff.max()), "changed": int(np.count_nonzero(diff)),
                             "above_one": int(np.count_nonzero(diff > 1))})
    return rows


def measure(pipes, images, reverse):
    ids = list(images)
    arms = list(pipes)
    if reverse:
        arms.reverse()
    calls, blocks = [], []
    for cycle in range(PROTOCOL["rounds"]):
        for slot, arm in enumerate(np.roll(arms, cycle).tolist()):
            pipe = pipes[arm]
            for idx in ids[:PROTOCOL["warmups_per_block"]]:
                pipe(images[idx])
            seq = np.roll(ids, 5 * cycle).tolist()
            torch.cuda.synchronize()
            block_start = time.perf_counter_ns()
            for idx in seq:
                start = time.perf_counter_ns()
                result = pipe(images[idx])
                stop = time.perf_counter_ns()
                calls.append([arm, cycle, idx, start, stop])
            torch.cuda.synchronize()
            block_stop = time.perf_counter_ns()
            blocks.append({"arm": arm, "round": cycle, "slot": slot, "ns": block_stop - block_start,
                           "last_id": idx, "rgb_sha256": digest(result)})
    return {"calls": calls, "blocks": blocks}


def worker(args):
    import tensorrt as trt

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    panel, quality_panel = panels()
    with h5py.File(args.data, "r") as ds:
        images = {r["id"]: read_rgb(ds, r["id"]) for r in panel}
    if any(digest(images[r["id"]]) != r["rgb_sha256"] for r in panel):
        raise ValueError("Timing panel RGB differs from registration")
    torch.cuda.init()
    empty = memory_mib()
    session, _, single = args.worker.partition("/")
    names = [single] if single else ARMS
    if session == "quality":
        names = [n for n in ARMS if n.endswith("_GPU")]
    nets = {}
    pipes = {}
    with torch.inference_mode():
        for name in names:
            backend = name.split("_")[0]
            if backend not in nets:
                nets[backend] = NativeDeviceDepth() if backend == "N0-single" else PureTRTBackend(args.plan)
            pipes[name] = Pipeline(name, nets[backend])
        info = {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "trt": trt.__version__, "platform": platform.platform(), "torch_threads": torch.get_num_threads(),
                "opencv_threads": cv2.getNumThreads()}
        if session == "quality":
            info["fidelity"] = check_fidelity(pipes, args.data, quality_panel)
        elif session != "isolated3":
            info.update(measure(pipes, images, session.endswith("2")))
        if single:
            info["memory"] = memory(pipes[single], images, empty)
    info["completed_utc"] = datetime.now(timezone.utc).isoformat()
    save(args.output, info)


def compute_pids():
    result = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"], text=True)
    return {int(line.strip()) for line in result.splitlines() if line.strip().isdigit()}


def registered_inputs(plan):
    files = ["scripts/part3/" + name for name in ("matched_protocol.json", "matched_benchmark.py",
             "benchmark.py", "engine.py", "render.py", "panel.json")]
    files += ["scripts/shared/" + name for name in ("blur.py", "unidepth.py", "nyu_data.py")]
    panel, _ = panels()
    return {"protocol": PROTOCOL, "panel": panel, "plan_sha256": sha256_file(plan),
            "sources": {name: sha256_file(ROOT / name) for name in files},
            "evidence": {name: sha256_file(ASSET_ROOT / "evidence" / name)
                         for name in ("measurements.zip", "n0_single_check.json")},
            "checkpoint": read_json(ROOT / "environment/unidepth-checkpoint.json")["checkpoint"]["files"]}


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=args.resume)
    inputs = registered_inputs(args.plan)
    seal = out / "registration.json"
    if seal.exists():
        if read_json(seal)["inputs"] != inputs:
            raise ValueError("Run inputs changed since registration")
    else:
        save(seal, {"created_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs})
    jobs = ["quality", "rotated1", "rotated2"]
    for rep in range(1, 4):
        jobs.extend(f"isolated{rep}/{arm}" for arm in (list(reversed(ARMS)) if rep == 2 else ARMS))
    records = {}
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    for name in jobs:
        token = name.replace("/", "-")
        target = out / (token + ".json")
        receipt = out / (token + ".sha256")
        if not (args.resume and receipt.is_file() and target.is_file()
                and receipt.read_text().strip() == sha256_file(target)):
            while True:
                while compute_pids():
                    time.sleep(1)
                cmd = [sys.executable, "-B", "-m", "scripts.part3.matched_benchmark", "--worker", name,
                       "--plan", str(args.plan.resolve()), "--data", str(args.data.resolve()), "--output", str(target.resolve())]
                with (out / (token + ".log")).open("a", encoding="utf-8") as log:
                    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    foreign = set()
                    while proc.poll() is None:
                        foreign.update(compute_pids() - {proc.pid})
                        time.sleep(0.7)
                if proc.returncode:
                    raise RuntimeError(f"{name} failed. See {log.name}")
                if not foreign:
                    break
                target.rename(out / f"{token}-shared-{time.time_ns()}.json")
                print(f"Repeating {name} after another GPU process was observed", flush=True)
            receipt.write_text(sha256_file(target) + "\n")
            print(f"Completed {name}", flush=True)
        records[name] = read_json(target)
    save(out / "records.json", {"registration": read_json(seal), "sessions": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
