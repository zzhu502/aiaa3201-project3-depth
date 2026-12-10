"""Redraw Figure 4 from its archived measurements using CPU Matplotlib."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BLUE = "#175776"
TEAL = "#147a73"


def draw(data, pdf, png):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42})
    fig, (speed, memory, builds) = plt.subplots(1, 3, figsize=(10.2, 2.88),
        gridspec_kw={"width_ratios": [1.18, 1.12, .85]})
    fig.subplots_adjust(left=.050, right=.995, bottom=.235, top=.85, wspace=.36)
    for ax in (speed, memory, builds):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=":", linewidth=.55, color="#aebdc4")
        ax.tick_params(length=3)
    speed.set_title("(a) Archived speed and accuracy", fontsize=9)
    styles = {
        "N0": ("o", "#687781", -7, 6), "L0": ("o", "#687781", 4, -12),
        "C0": ("P", TEAL, -6, -15), "D0": ("*", BLUE, -8, 8),
        "H0": ("s", "#9b512e", 5, -2), "full8": ("x", "#a43d36", -8, 7),
        "enc8": ("D", "#7156a3", 4, -6), "392×518": ("^", "#416c92", -7, 5),
        "462×616": ("^", "#416c92", 6, -1),
    }
    for name, pt in data["points"].items():
        marker, color, dx, dy = styles[name]
        x, y = pt["p50_ms"], pt["absrel"]
        speed.scatter(x, y, marker=marker, s=85 if name == "D0" else 29, color=color, zorder=3)
        speed.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points",
                       fontsize=7.2, weight="bold" if name in ("D0", "C0") else "normal")
    speed.set(xlabel="Archived panel P50 (ms)", ylabel="NYU AbsRel, 654 images",
              xlim=(3.7, 27), ylim=(.1082, .1183))

    memory.set_title("(b) Memory above the empty context", fontsize=9)
    colors = {"engine": "#447eac", "context": "#d17b36", "buffers": "#55a781", "total": "#59636f"}
    labels = ["N0", "H0", "Rebuild", "C0", "D0"]
    for x, name in enumerate(labels):
        height = 0
        for stage, value in data["memory_mib"][name].items():
            memory.bar(x, value, bottom=height, width=.58, color=colors[stage])
            height += value
        memory.text(x, height + 10, f"{height:.0f}", ha="center", fontsize=7.3, weight="bold")
    memory.set_xticks(range(len(labels)), ["N0", "H0", "Rebuild\n434", "C0", "D0"])
    memory.set(ylabel="Peak increment (MiB)", ylim=(0, 838), yticks=[0, 200, 400, 600, 800])
    keys = [("total", "Total only"), ("engine", "Engine"), ("context", "Context"), ("buffers", "I/O")]
    memory.legend(handles=[Patch(color=colors[k], label=v) for k, v in keys],
                  loc="upper center", bbox_to_anchor=(.5, -.17), ncol=4, fontsize=6.4,
                  columnspacing=.65, handlelength=.85, frameon=False)

    builds.set_title("(c) Native-grid cold builds", fontsize=9)
    for i, b in enumerate(data["cold_builds"]):
        for offset, key, color in [(-.17, "dev_median_ms", BLUE), (.17, "dev_p95_ms", "#71b3d4")]:
            val = b[key]
            builds.bar(i+offset, val, width=.33, color=color)
            builds.text(i+offset, val+.13, f"{val:.2f}", ha="center", fontsize=6.6)
    builds.axhline(10, color="#ad4844", lw=.9, ls="--")
    builds.text(.02, 10.08, "10 ms P95 target", transform=builds.get_yaxis_transform(),
                fontsize=6.9, va="bottom", color="#8e3834")
    builds.set_xticks(range(3), ["Build 1\n(frozen)", "Build 2", "Build 3"])
    builds.set(ylabel="Development latency (ms)", ylim=(0, 11.1))
    builds.legend(handles=[Patch(color=BLUE, label="P50"), Patch(color="#71b3d4", label="P95")],
                  loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False, fontsize=6.8)
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None}, facecolor="white")
    if png is not None:
        fig.savefig(png, dpi=245, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Figure 4 plotting JSON")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.data.read_text(encoding="utf-8")), args.pdf, args.png)
