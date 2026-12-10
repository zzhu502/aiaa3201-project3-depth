"""Replay the paired application results on CPU from the public records or the submitted ZIP."""
import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from scripts.shared.files import ASSET_ROOT, read_json


def paired_effect(baseline, candidate, protocol):
    """Keep sessions fixed, sampling the same scene and within-session round in both arms."""
    n_sessions, n_rounds, n_scenes = baseline.shape
    draws = protocol["bootstrap_draws"]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    cycles = rng.integers(n_rounds, size=(draws, n_sessions, n_rounds, 1))
    scenes = rng.integers(n_scenes, size=(draws, 1, 1, n_scenes))
    sessions = np.arange(n_sessions).reshape(1, n_sessions, 1, 1)
    x = np.percentile(baseline[sessions, cycles, scenes], [50, 95], axis=(1, 2, 3))
    y = np.percentile(candidate[sessions, cycles, scenes], [50, 95], axis=(1, 2, 3))
    result = {}
    for k, pct in enumerate((50, 95)):
        a, b = np.percentile(baseline, pct), np.percentile(candidate, pct)
        result[f"p{pct}"] = {"saved_ms": float(a - b), "speedup": float(a / b),
                             "ci95_saved_ms": np.percentile(x[k] - y[k], [2.5, 97.5]).tolist(),
                             "ci95_speedup": np.percentile(x[k] / y[k], [2.5, 97.5]).tolist()}
    return result


def verify_references(records, evidence):
    with ZipFile(evidence / "measurements.zip") as archive:
        freeze = json.loads(archive.read("freeze.json"))
        original = {r["id"]: r for r in json.loads(archive.read("quality.json"))["quality"]
                    if r["method"] == "D0_GPU"}
    native = read_json(evidence / "n0_single_check.json")["n0_single_sha256"]
    if records["registration"]["inputs"]["panel"] != freeze["timing"]:
        raise ValueError("Timing images differ from the frozen development panel")
    expected = set(freeze["quality_ids"])
    for backend in ("N0-single", "D0"):
        rows = [r for r in records["sessions"]["quality"]["fidelity"] if r["backend"] == backend]
        if {r["id"] for r in rows} != expected:
            raise ValueError("Fidelity IDs differ from the frozen panel")
        for r in rows:
            idx = r["id"]
            ref = native[str(idx)] if backend == "N0-single" else original[idx]["depth_sha256"]
            if r["archive_depth"] != ref or r["scene"] != original[idx]["scene"]:
                raise ValueError(f"Frozen reference differs for {backend}/{idx}")


def table_tex(summary):
    rows = [r"\noindent\begin{minipage}{\columnwidth}\centering\footnotesize",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule",
            r"Depth / blur & P50 / P95 (ms) & FPS & Peak / extra (MiB)\\\midrule"]
    for backend in ("N0-single", "D0"):
        for renderer in ("SciPy", "GPU"):
            v = summary["pooled"][backend + "_" + renderer]
            rows.append(f"{backend} / {renderer} & {v['p50_ms']:.2f} / {v['p95_ms']:.2f} & "
                        f"{v['fps']:.1f} & {v['absolute_mib']:.1f} / {v['increment_mib']:g}" + r"\\")
    rows += [r"\bottomrule\end{tabular*}\end{minipage}", ""]
    return "\n".join(rows)


def summarize(records):
    inputs = records["registration"]["inputs"]
    protocol, panel, sessions = inputs["protocol"], inputs["panel"], records["sessions"]
    if protocol != read_json(Path(__file__).with_name("matched_protocol.json")):
        raise ValueError("Registration and replay protocol differ")
    arms, rounds = protocol["arms"], protocol["rounds"]
    ids = [r["id"] for r in panel]
    if len(set(ids)) != 24 or len({r["scene"] for r in panel}) != 24:
        raise ValueError("Invalid paired timing panel")
    fidelity = sessions["quality"]["fidelity"]
    checks = {}
    quality = {}
    for backend in ("N0-single", "D0"):
        rows = [r for r in fidelity if r["backend"] == backend]
        if len(rows) != 604 or len({r["id"] for r in rows}) != 604 or len({r["scene"] for r in rows}) != 185:
            raise ValueError("Incomplete fidelity panel")
        quality[backend] = {"images": len(rows), "scenes": len({r["scene"] for r in rows}),
                            "archive_depth_matches": sum(r["depth"] == r["archive_depth"] for r in rows),
                            "channels": len(rows) * 480 * 640 * 3, "changed": sum(r["changed"] for r in rows),
                            "above_one": sum(r["above_one"] for r in rows),
                            "maximum_dn": max(r["maximum_dn"] for r in rows)}
        for r in rows:
            checks[backend + "_GPU", r["id"]] = r["gpu"]
            checks[backend + "_SciPy", r["id"]] = r["scipy"]

    def timings(name, arm):
        session = sessions[name]
        calls = [r for r in session["calls"] if r[0] == arm]
        by_id = {(cycle, idx): stop - start for _, cycle, idx, start, stop in calls}
        blocks = [r for r in session["blocks"] if r["arm"] == arm]
        if len(by_id) != len(calls) or len(calls) != rounds * len(ids) or len(blocks) != rounds:
            raise ValueError(f"Incomplete timing for {name}/{arm}")
        order = arms[::-1] if name.endswith("2") else arms
        for cycle, b in enumerate(blocks):
            last = np.roll(ids, 5 * cycle)[-1]
            expected_slot = np.roll(order, cycle).tolist().index(arm) if name.startswith("rotated") else 0
            if (b["last_id"] != last or b["round"] != cycle or b["slot"] != expected_slot or
                    b["rgb_sha256"] != checks[arm, last] or b["ns"] < sum(by_id[cycle, i] for i in ids)):
                raise ValueError(f"Invalid timing block or rendered output in {name}/{arm}")
        matrix = np.array([[by_id[n, idx] / 1e6 for idx in ids] for n in range(rounds)])
        if np.min(matrix) <= 0:
            raise ValueError("Nonpositive latency")
        return matrix, sum(b["ns"] for b in blocks) / 1e6

    def stats(ms, wall):
        return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
                "fps": 1000 * ms.size / wall}

    pooled, windows, matrices = {}, {}, {}
    for arm in arms:
        mixed = [timings("rotated" + str(i), arm) for i in (1, 2)]
        matrices[arm] = np.stack([x[0] for x in mixed])
        pooled[arm] = stats(matrices[arm], sum(x[1] for x in mixed))
        windows[arm] = {f"rotated{i}": stats(*pair) for i, pair in enumerate(mixed, 1)}
        for i in (1, 2):
            windows[arm][f"isolated{i}"] = stats(*timings(f"isolated{i}/{arm}", arm))
        memories = [sessions[f"isolated{i}/{arm}"]["memory"] for i in (1, 2, 3)]
        if any(r["samples"] < 2 or abs(r["absolute_mib"] - r["empty_mib"] - r["increment_mib"]) > 1e-6
               for r in memories):
            raise ValueError("Invalid memory sample")
        pooled[arm].update({k: median(r[k] for r in memories) for k in ("empty_mib", "absolute_mib", "increment_mib")})
    effects = {renderer: paired_effect(matrices["N0-single_" + renderer], matrices["D0_" + renderer], protocol)
               for renderer in ("SciPy", "GPU")}
    return {"timing_images": len(ids), "mixed_calls_per_arm": matrices[arms[0]].size,
            "pooled": pooled, "by_session": windows, "deployment_effect": effects, "quality": quality,
            "plan_sha256": inputs["plan_sha256"], "gpu": sessions["rotated1"]["gpu"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ASSET_ROOT / "evidence/matched_records.json",
                        help="Raw JSON or Canvas depth_results.zip")
    parser.add_argument("--check", type=Path, help="Check against a saved JSON summary")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--latex", type=Path, help="Write the four rows used in the paper")
    args = parser.parse_args()
    if args.records.suffix.lower() == ".zip":
        with ZipFile(args.records) as archive:
            records = json.loads(archive.read("part3/application/matched/records.json"))
            result = summarize(records)
            if result != json.loads(archive.read("part3/application/matched/summary.json")):
                raise ValueError("Submitted summary differs from the raw records")
    else:
        records = read_json(args.records)
        result = summarize(records)
    verify_references(records, ASSET_ROOT / "evidence")
    if args.check and result != read_json(args.check):
        raise ValueError("Saved summary differs from the raw records")
    body = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(body + "\n")
    if args.latex:
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        with args.latex.open("x", encoding="utf-8", newline="\n") as output:
            output.write(table_tex(result))
    print(body)


if __name__ == "__main__":
    main()
