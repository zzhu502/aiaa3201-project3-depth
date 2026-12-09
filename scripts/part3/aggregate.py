"""Verify all study receipts and generate the statistics and the paper's stage chart."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from zipfile import ZipFile

from scripts.shared.files import ASSET_ROOT, staged_directory

ARMS = ("N0_SciPy", "D0_SciPy", "D0_OpenCV", "D0_GPU", "C0_GPU")
FREEZE_SHA256 = "e14382dcaf8cd4dc8a6f6be5f5d675955bb0021701773af4d4baf50c24c569e1"
LABELS = ["PyTorch + SciPy", "D0 + SciPy", "D0 + OpenCV", "D0 + GPU", "C0 + GPU"]


def timing(record, name, ids):
    rows = [r for r in record["times"] if r["method"] == name]
    values = {(r["round"], r["id"]): r["ms"] for r in rows}
    if len(rows) != 5 * len(ids) or len(rows) != len(values):
        raise ValueError(f"Incomplete timing for {name}")
    matrix = np.array([[values[n, i] for i in ids] for n in range(5)])
    blocks = [r for r in record["blocks"] if r["method"] == name]
    wall = sum(r["wall_ms"] for r in blocks)
    if len(blocks) != 5 or sum(b["frames"] for b in blocks) != matrix.size or not (0 < matrix.sum() <= wall):
        raise ValueError(f"Invalid elapsed time for {name}")
    q50, q95 = np.percentile(matrix, [50, 95])
    return {"p50": q50, "p95": q95, "fps": matrix.size * 1000 / wall}, matrix


def paired_gain(base, gpu):
    rng = np.random.default_rng(20261209)
    cycles = rng.integers(0, 5, (2000, 5, 1))
    scenes = rng.integers(0, 24, (2000, 1, 24))
    x = np.percentile(base[cycles, scenes], [50, 95], axis=(1, 2))
    y = np.percentile(gpu[cycles, scenes], [50, 95], axis=(1, 2))
    gains = 100 * (1 - y / x)
    result = {}
    for k, pct in enumerate((50, 95)):
        result[f"p{pct}"] = {"reduction_pct": 100 * (1 - np.percentile(gpu, pct) / np.percentile(base, pct)),
                             "ci95_pct": np.percentile(gains[k], [2.5, 97.5]).tolist()}
    return result


def stage_figure(summary, out):
    stage = summary["stages"]
    fig = plt.figure(figsize=(7.1, 2.18))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1.0], left=.168, right=.992, bottom=.23, top=.79, wspace=.05)
    ax = fig.add_subplot(gs[0, 0])
    table = fig.add_subplot(gs[0, 1], sharey=ax)
    blue, orange = "#18506b", "#c86a25"
    for i, name in enumerate(ARMS):
        a, b = stage[name]["depth_ms"], stage[name]["render_ms"]
        ax.barh(i, a, color=blue, height=.63, label="Depth delivery" if i == 0 else None)
        ax.barh(i, b, left=a, color=orange, height=.63, label="Blur and RGB delivery" if i == 0 else None)
        ax.text(a / 2, i, f"{a:.1f}", ha="center", va="center", color="white", fontsize=7.4)
        if b >= 5:
            ax.text(a + b / 2, i, f"{b:.1f}", ha="center", va="center", color="white", fontsize=7.4)
        else:
            ax.text(a + b + 0.7, i, f"{b:.1f}", ha="left", va="center", color="#8a4416", fontsize=7.4)
        time_stats = summary["pooled"][name]
        mem = summary["memory"][name]
        for x, val in zip((.21, .54, .84),
                           (f"{time_stats['p50']:.2f} / {time_stats['p95']:.2f}", f"{time_stats['fps']:.1f}",
                            f"{mem['absolute_mib']:.1f} / {mem['increment_mib']:.0f}")):
            table.text(x, i, val, va="center", ha="center", fontsize=7.8, weight="bold" if name == "D0_GPU" else "normal")
    ax.set_yticks(range(len(ARMS)), LABELS, fontsize=8)
    ax.get_yticklabels()[3].set_weight("bold")
    ax.set_ylim(len(ARMS) - .45, -.55)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#dce3e7", linewidth=.5)
    ax.set_xlabel("Instrumented mean time (ms)", fontsize=8)
    ax.tick_params(axis="both", length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    table.set_xlim(0, 1)
    table.set_axis_off()
    for x, title in zip((.21, .54, .84), ("P50 / P95\n(ms)", "Serial\nFPS", "Peak / extra\n(MiB)")):
        table.text(x, 1.045, title, transform=table.transAxes, ha="center", va="bottom", fontsize=7.6, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.035), frameon=False, ncol=2, fontsize=7.2,
              handlelength=1.1, columnspacing=.8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"application_stages.{ext}", dpi=210, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def aggregate(archive):
    frozen = archive.read("freeze.json")
    if hashlib.sha256(frozen).hexdigest() != FREEZE_SHA256:
        raise ValueError("The historical study registration differs")
    freeze = json.loads(frozen)
    ids = [r["id"] for r in freeze["timing"]]

    def verified(session):
        body = archive.read(session + ".json")
        receipt = json.loads(archive.read("logs/" + session + ".json"))
        if receipt["foreign_gpu_pids"] or hashlib.sha256(body).hexdigest() != receipt["accepted_sha256"]:
            raise ValueError(f"Invalid process receipt for {session}")
        data = json.loads(body)
        if data["test_gt_reads"] or data["protocol_sha256"] != freeze["hashes"]["direction_e/gpu_blur/protocol.json"]:
            raise ValueError(f"Unexpected protocol for {session}")
        return data

    result = {"sessions": {}, "primary_gain": {}, "pooled": {}, "memory": {}, "stages": {}, "quality": {}}
    matrices, blocks, stages, hashes = {}, [], [], {}
    for n in ("rotated1", "rotated2", "isolated1", "isolated2"):
        result["sessions"][n] = {}
        mixed = verified(n) if n.startswith("rotated") else None
        if mixed:
            stages.extend(mixed["stages"])
            blocks.extend(mixed["blocks"])
        for arm in ARMS:
            record = mixed or verified(n + "_" + arm)
            stat, mx = timing(record, arm, ids)
            result["sessions"][n][arm], matrices[n, arm] = stat, mx
            outputs = record["output_hashes"][arm]
            if hashes.setdefault(arm, outputs) != outputs:
                raise ValueError(f"Output changed across runs for {arm}")
        result["primary_gain"][n] = paired_gain(matrices[n, "D0_OpenCV"], matrices[n, "D0_GPU"])

    for arm in ARMS:
        mem = [verified(f"isolated{i}_{arm}")["memory"] for i in (1, 2, 3)]
        result["memory"][arm] = {k: median(v[k] for v in mem) for k in ("empty_mib", "absolute_mib", "increment_mib")}
        matrix = np.stack([matrices[n, arm] for n in ("rotated1", "rotated2")])
        wall_ms = sum(b["wall_ms"] for b in blocks if b["method"] == arm)
        result["pooled"][arm] = {"p50": float(np.percentile(matrix, 50)), "p95": float(np.percentile(matrix, 95)),
                                 "fps": 1000 * matrix.size / wall_ms}
        seg = [r for r in stages if r["method"] == arm]
        if len(seg) != 240 or any(abs(r["depth_ms"] + r["render_ms"] - r["total_ms"]) > 1e-8 for r in seg):
            raise ValueError("Incomplete stage accounting")
        result["stages"][arm] = {k: fmean(r[k] for r in seg) for k in ("depth_ms", "render_ms", "total_ms")}

    all_q = verified("quality")["quality"]
    for arm in ("D0_GPU", "D0_OpenCV", "C0_GPU"):
        rows = [q for q in all_q if q["method"] == arm]
        if len(rows) != 604 or {r["id"] for r in rows} != set(freeze["quality_ids"]):
            raise ValueError(f"Incomplete quality panel for {arm}")
        if any(r["output_sha256"] != hashes[arm][str(r["id"])] for r in rows if r["id"] in ids):
            raise ValueError(f"Timed image differs from the quality image for {arm}")
        count = len(rows) * 480 * 640 * 3
        result["quality"][arm] = {"images": len(rows), "scenes": len({r["scene"] for r in rows}),
              "channels": count, "changed": sum(r["changed_channels"] for r in rows),
              "above_one": sum(r["above_one"] for r in rows), "max_dn": max(r["max_dn"] for r in rows),
              "mean_dn": sum(r["sum_dn"] for r in rows) / count,
              "cases": {str(r["id"]): [r["roi_max_dn"], r["roi_changed_channels"]] for r in rows if "roi_max_dn" in r}}
    cv_mem = result["memory"]["D0_OpenCV"]["increment_mib"]
    gpu_mem = result["memory"]["D0_GPU"]["increment_mib"]
    primary = ("rotated1", "rotated2")
    result["decision"] = {
        "both_mixed_p50_p95_lower": all(result["primary_gain"][n][k]["reduction_pct"] > 0 for n in primary for k in ("p50", "p95")),
        "full_frame_quality_within_1": result["quality"]["D0_GPU"]["max_dn"] <= 1,
        "gpu_minus_fast_cpu_mib": gpu_mem - cv_mem, "within_128_mib": gpu_mem - cv_mem <= 128,
        "all_four_windows_above_100fps_below_10ms_p95": all(s["D0_GPU"]["fps"] > 100 and s["D0_GPU"]["p95"] < 10 for s in result["sessions"].values()),
    }
    result["decision"]["selected"] = "D0_GPU" if all(result["decision"][k] for k in
        ("both_mixed_p50_p95_lower", "full_frame_quality_within_1", "within_128_mib")) else "D0_OpenCV"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=ASSET_ROOT / "evidence/measurements.zip")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.measurements) as archive:
        result = aggregate(archive)
        if result != json.loads(archive.read("summary.json")):
            raise ValueError("Recomputed values differ from the published table")
    with staged_directory(args.output) as out:
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage_figure(result, out)
    print(json.dumps(result["decision"]))


if __name__ == "__main__":
    main()
