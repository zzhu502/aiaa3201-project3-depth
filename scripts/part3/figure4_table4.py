"""Reproduce report Figure 4 and Table 4 on CPU from the Canvas results."""
import argparse
import csv
from collections import defaultdict
from contextlib import nullcontext
import hashlib
from io import StringIO
import json
from pathlib import Path, PurePosixPath
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from scripts.part3.render_figure4 import draw
from scripts.shared.files import staged_directory


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return list(csv.DictReader(StringIO(path.read_bytes().decode("utf-8-sig"))))


def panel_ms(rows, panel):
    keys = [(int(row["round"]), int(row["id"])) for row in rows]
    if len(keys) != len(panel) or set(keys) != panel:
        raise ValueError("Timing records differ from the five rounds of the frozen 24-image panel")
    return np.array([float(row["ms"]) for row in rows])


def figure4(app, freeze, panel):
    published = read_json(app / "figure4_data.json")
    for source in published["sources"]:
        record = app / PurePosixPath(source["path"]).name
        if hashlib.sha256(record.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Figure 4 source digest differs for {record.name}")
    reuse = read_json(app / "official_reuse.json")
    depth = read_json(app / "depth_stats.json")["memory"]
    native = reuse["official_654_pure_arms"]
    points = {}
    for arm in ("N0", "L0", "H0", "C0", "D0"):
        points[arm] = {"p50_ms": native["archived_hardware"][arm]["rotated"]["median"],
                       "absrel": native["means"][arm]["abs_rel"]}
    for arm, key in (("full8", "full8"), ("enc8", "int8")):
        run = reuse["quantization_and_routing_ablations"]["arms"][key]
        points[arm] = {"p50_ms": run["official_latency"]["median_ms"],
                       "absrel": run["official_accuracy"]["abs_rel"]}
    sweep = reuse["resolution_sweep_and_memory_anatomy"]
    for arm, key in (("392×518", "392x518_small"), ("462×616", "462x616_middle")):
        run = sweep["sweep"][key]["official"]
        points[arm] = {"p50_ms": run["median"], "absrel": run["abs_rel"]}

    memory = {}
    for arm, key in (("H0", "original"), ("Rebuild", "rebuild"), ("C0", "center")):
        stages = sweep["staged_memory_mib"][key]["stages_mib"]
        memory[arm] = {name: stages[name] - stages[previous] for name, previous in
                       (("engine", "empty"), ("context", "engine"), ("buffers", "context"))}
    for arm in ("N0", "D0"):
        memory[arm] = {"total": depth[arm]["peak_increment_median_mib"]}

    builds = []
    selected = []
    onnx_hash = read_json(app / "builds/default_export.json")["source_hash"]
    for source in reuse["d0_cold_build_variance"]:
        build_id = source["build_id"]
        folder = app / f"builds/{build_id}"
        receipt = read_json(folder / "center_build.json")
        if receipt["source_hash"] != onnx_hash or any(
            receipt[key] != source[key] for key in ("plan_hash", "source_hash", "seconds", "plan_bytes", "context_bytes")
        ):
            raise ValueError(f"Build {build_id} differs from its original receipt")
        latency = panel_ms(read_rows(folder / "timing.csv"), panel)
        median, p95 = np.percentile(latency, [50, 95])
        mem = read_json(folder / "memory/D0-build.json")
        build = {"build_id": build_id, "plan_hash": receipt["plan_hash"], "dev_median_ms": median,
                 "dev_p95_ms": p95, "memory_increment_mib": mem["peak"] - mem["empty"]}
        if any(build[key] != source[key] for key in build) or build["memory_increment_mib"] != mem["increment"]:
            raise ValueError(f"Build {build_id} timing or memory differs from the archived measurements")
        builds.append(build)
        plan = f"direction_e/rtx_calibrated/runs/rtx4060ti_02/out/builds/{build_id}/default.plan"
        if freeze["hashes"].get(plan) == receipt["plan_hash"]:
            selected.append(build_id)
    if selected != [published["frozen_build"]]:
        raise ValueError("The frozen application plan differs from the plan identified in Figure 4")
    result = {"points": points, "memory_mib": memory, "empty_context_mib": depth["D0"]["empty_median_mib"],
              "cold_builds": builds, "frozen_build": selected[0], "sources": published["sources"]}
    if result != published:
        raise ValueError("The recomputed data differ from the Figure 4 plotting record")
    return result


def latency_table(scipy, panel):
    sessions = defaultdict(list)
    for row in read_rows(scipy / "blur_timing.csv"):
        sessions[row["session"], row["method"]].append(row)
    cpu_summary = read_json(scipy / "blur_stats.json")["offclock_cpu_blur_ms"]

    def offclock(session):
        receipt = read_json(scipy / f"sessions/blur_{session}.json")
        observation = receipt["offclock_cpu_blur_ms"]
        if receipt["session"] != session or observation["n"] != 24 or observation != cpu_summary[session]:
            raise ValueError(f"Incorrect CPU renderer measurement for {session}")
        return observation["p50"]

    lines = ["## Table 4a. End-to-end latency with SciPy CPU rendering (ms)", "",
             "| Arm | Rotated P50 | Rotated P95 | Isolated W1 P50 | Isolated W2 P50 | CPU render P50 (rotated / W1) |",
             "|---|---:|---:|---:|---:|---:|"]
    cpu_rotated = offclock("rotated")
    for arm in ("N0", "N0-single", "D0", "C0"):
        p50, p95 = np.percentile(panel_ms(sessions["rotated", arm], panel), [50, 95])
        w1 = np.median(panel_ms(sessions[f"w1-{arm}", arm], panel))
        w2 = np.median(panel_ms(sessions[f"w2-{arm}", arm], panel))
        cpu_w1 = offclock(f"w1-{arm}")
        lines.append(f"| {arm} | {p50:.2f} | {p95:.2f} | {w1:.2f} | {w2:.2f} | {cpu_rotated:.2f} / {cpu_w1:.2f} |")
    lines += ["", "Each end-to-end window covers five rounds on 24 development scenes. "
              "The CPU render column uses the separately recorded session medians."]
    return lines


def fidelity_table(scipy):
    rows = read_rows(scipy / "blur_quality.csv")
    stats = read_json(scipy / "blur_quality_stats.json")
    scenes, group = np.unique([row["scene"] for row in rows], return_inverse=True)
    if len(rows) != len({row["id"] for row in rows}) or (len(rows), len(scenes)) != (604, 185):
        raise ValueError("Incomplete Table 4 fidelity panel")
    metrics = ["gap_DN_D0_N0", "gap_DN_C0_N0", "delta_GT_DN_D0_N0", "delta_GT_DN_C0_N0",
               "frac_ge8_D0_N0", "frac_ge8_C0_N0", "N0_GT_DN"]
    values = np.array([[float(row[k]) for k in metrics] for row in rows])
    # Resample whole scenes. All images within the sampled scenes keep equal weight.
    sums = np.zeros((len(scenes), len(metrics)))
    np.add.at(sums, group, values)
    rng = np.random.default_rng(stats["bootstrap_seed"])
    sample = rng.integers(len(scenes), size=(stats["bootstrap_draws"], len(scenes)))
    draws = sums[sample].sum(axis=1) / np.bincount(group)[sample].sum(axis=1)[:, None]
    estimates = np.vstack([values.mean(axis=0), np.quantile(draws, [0.025, 0.975], axis=0)])
    by_metric = dict(zip(metrics, estimates.T))
    for metric, observed in by_metric.items():
        saved = stats["metrics"][metric]["mean"]
        np.testing.assert_allclose(observed, [saved["value"], *saved["ci95"]], rtol=0, atol=1e-12)

    lines = ["## Table 4b. Blur fidelity versus N0 and the filled-GT render (8-bit DN)", "",
             "| Pair | Mean gap [95% CI] | Fraction ≥ 8 DN | ΔGT [95% CI] |", "|---|---:|---:|---:|"]
    for arm in ("D0", "C0"):
        gap, lo, hi = by_metric[f"gap_DN_{arm}_N0"]
        delta, dlo, dhi = by_metric[f"delta_GT_DN_{arm}_N0"]
        fraction = by_metric[f"frac_ge8_{arm}_N0"][0]
        lines.append(f"| {arm} vs. N0 | {gap:.3f} [{lo:.3f}, {hi:.3f}] | {100*fraction:.3f}% | "
                     f"{delta:+.3f} [{dlo:+.3f}, {dhi:+.3f}] |")
    baseline = by_metric["N0_GT_DN"][0]
    lines += ["", f"604 images from 185 scenes, evaluated on the valid NYU mask. "
              f"N0 GT blur MAE is {baseline:.3f} DN."]
    return lines


def compute(root):
    app = root / "part3/application"
    freeze = read_json(app / "freeze.json")
    ids = {row["id"] for row in freeze["timing"]}
    if len(ids) != 24:
        raise ValueError("Expected the frozen 24-image timing panel")
    panel = {(round_id, image) for round_id in range(5) for image in ids}
    figure = figure4(app, freeze, panel)
    table = latency_table(app / "scipy", panel) + [""] + fidelity_table(app / "scipy")
    return figure, "\n".join(table) + "\n"


def reproduce(root, output):
    figure, table = compute(root)
    with staged_directory(output) as out:
        draw(figure, out / "figure4.pdf", None)
        (out / "table4.md").write_text(table, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Canvas ZIP or its extracted root")
    parser.add_argument("--output", type=Path, required=True, help="New directory for figure4.pdf and table4.md")
    args = parser.parse_args()
    with (nullcontext() if args.results.is_dir() else ZipFile(args.results)) as archive:
        reproduce(args.results if archive is None else ZipPath(archive), args.output)
    print(f"Wrote {args.output / 'figure4.pdf'} and {args.output / 'table4.md'}")


if __name__ == "__main__":
    main()
