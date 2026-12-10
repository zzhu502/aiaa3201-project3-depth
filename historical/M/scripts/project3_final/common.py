"""Paths and records for the independent Project 3 integration."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_unidepth_sample import sha256_file


COURSE = ROOT / "instruction&requirement/Project_3__Monocular_Metric_Depth_Estimation_and_Video_Consistency.pdf"
COURSE_SHA256 = "ea65076917e87febb0c3c67773b9fc6edf304e2821a74266a03f22ef33abc226"
NYU = ROOT / "outputs/nyu/unidepth_v2_vits14"
SPATIAL = NYU / "spatial_residual_independent_20261115"
ADJUSTMENT = SPATIAL / "adjustment_20261116"
CANDIDATE = ADJUSTMENT / "candidate_development_only"
HISTORICAL = SPATIAL / "test_once_final"
FINAL = ROOT / "outputs/project3_final_spatial_075"
TEST = FINAL / "nyu_test_075"
DELIVERY = FINAL / "delivery"
STEREO = ROOT / "outputs/part1_stereo"
VIDEO = ROOT / "outputs/video/davis_rollercoaster"
VIDEO_SOURCE = ROOT / "third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4"
REPORT_PDF = ROOT / "output/pdf/project3_final_spatial_075.pdf"
METHODS = ("raw", "global_B", "camera_scale", "spatial_residual")
METRICS = ("abs_rel", "rmse_m", "delta1")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_files(directory, manifest):
    for name, digest in manifest.items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Digest mismatch for {directory / name}")


def hashes(paths):
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in paths}
