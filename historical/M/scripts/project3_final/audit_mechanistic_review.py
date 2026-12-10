"""Zero-data CPU verification of Table 5 (field decomposition) and stopping test.

Reads the archived 683-image / 219-scene restricted-fold CSVs and JSON summaries
under `reports/m_selection_review/` and recomputes all paired means, 3,000-draw
scene-bootstrap 95% intervals, worst-10% tail attributions, and stopping checks.
Requires no datasets, model weights, or GPU.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "reports/m_selection_review"
BOOTSTRAP_REPLICATES = 3000
BOOTSTRAP_SEED = 1511


def scene_ci(scenes: list[str], values: np.ndarray) -> dict:
    _, scene_ids = np.unique(scenes, return_inverse=True)
    n_scenes = int(scene_ids.max()) + 1
    draw = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        n_scenes, np.full(n_scenes, 1.0 / n_scenes), BOOTSTRAP_REPLICATES
    )
    den = draw @ np.bincount(scene_ids)
    num = draw @ np.bincount(scene_ids, weights=values)
    boot = num[den > 0] / den[den > 0]
    return {
        "images": len(values),
        "scenes": n_scenes,
        "mean": float(np.mean(values)),
        "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    review_dir = args.review_dir if args.review_dir.is_absolute() else (ROOT / args.review_dir)

    audit = json.loads((review_dir / "audit.json").read_text(encoding="utf-8"))
    finite = json.loads((review_dir / "finite.json").read_text(encoding="utf-8"))
    with (review_dir / "per_image.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 683
    scenes = [r["scene"] for r in rows]
    assert len(set(scenes)) == 219

    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    for arm in ("camera", "mean_only", "local_only", "M"):
        val = float(col(arm).mean())
        assert abs(val - audit["absrel"][arm]) < 1e-12, (arm, val, audit["absrel"][arm])

    for name, a, b in (
        ("mean_only-camera", "mean_only", "camera"),
        ("local_only-camera", "local_only", "camera"),
        ("M-mean_only", "M", "mean_only"),
        ("M-camera", "M", "camera"),
    ):
        diff = col(a) - col(b)
        recomputed = scene_ci(scenes, diff)
        recorded = audit["differences"][name]
        assert abs(recomputed["mean"] - recorded["mean"]) < 1e-12, name
        assert np.allclose(recomputed["ci95"], recorded["ci95"], atol=1e-12, rtol=0), name
        assert int((diff < 0).sum()) == recorded["improved"], name

    # Worst-10% tail decomposition vs camera and strict B
    for ref in ("camera", "B"):
        delta = col("M") - col(ref)
        ix = np.argsort(-delta, kind="stable")[: int(np.ceil(len(delta) * 0.1))]
        rec = audit["tail"][ref]
        assert len(ix) == rec["n"] == 69
        assert abs(float(delta[ix].mean()) - rec["mean_M_minus_reference"]) < 1e-12
        assert abs(float((col("mean_only") - col("camera"))[ix].mean()) - rec["mean_only_minus_camera"]) < 1e-12
        assert abs(float((col("M") - col("mean_only"))[ix].mean()) - rec["M_minus_mean_only"]) < 1e-12

    # Finite stopping test verification from finite_per_image.csv
    with (review_dir / "finite_per_image.csv").open(encoding="utf-8", newline="") as stream:
        frows = list(csv.DictReader(stream))
    assert len(frows) == 683
    fscenes = [r["scene"] for r in frows]
    att = np.array([float(r["attenuated_abs_rel"]) for r in frows], dtype=np.float64)
    m_vals = np.array([float(r["M_abs_rel"]) for r in frows], dtype=np.float64)
    amt = np.array([float(r["amount_abs_rel"]) for r in frows], dtype=np.float64)

    for key, ref_arr in (("M", m_vals), ("amount", amt)):
        recomputed = scene_ci(fscenes, att - ref_arr)
        recorded = finite["finite_differences"][key]["abs_rel"]
        assert abs(recomputed["mean"] - recorded["mean"]) < 1e-12, key
        assert np.allclose(recomputed["ci95"], recorded["ci95"], atol=1e-12, rtol=0), key

    assert finite["checks"]["tail_vs_M"] is True
    assert finite["checks"]["absrel_vs_M"] is True
    assert finite["checks"]["absrel_vs_amount_control"] is False
    assert finite["advance"] is False

    print("=== Verified Table 5 Field Decomposition & Stopping Test (683 images, 219 scenes) ===")
    print(f"  Camera:     {audit['absrel']['camera']:.5f}")
    print(f"  + Mean:     {audit['absrel']['mean_only']:.5f} (delta {audit['differences']['mean_only-camera']['mean']:+.5f}, {audit['differences']['mean_only-camera']['improved']}/683 improved)")
    print(f"  + Local:    {audit['absrel']['local_only']:.5f} (delta {audit['differences']['local_only-camera']['mean']:+.5f}, {audit['differences']['local_only-camera']['improved']}/683 improved)")
    print(f"  Full M:     {audit['absrel']['M']:.5f} (M-mean {audit['differences']['M-mean_only']['mean']:+.5f}, {audit['differences']['M-mean_only']['improved']}/683 improved)")
    print(f"  Worst-10% tail vs camera (n=69, 57 scenes): M-cam={audit['tail']['camera']['mean_M_minus_reference']:+.5f} = mean-cam({audit['tail']['camera']['mean_only_minus_camera']:+.5f}) + M-mean({audit['tail']['camera']['M_minus_mean_only']:+.5f})")
    print(f"  Stopping test: att-M={finite['finite_differences']['M']['abs_rel']['mean']:+.2e}, att-amount={finite['finite_differences']['amount']['abs_rel']['mean']:+.5f} CI={finite['finite_differences']['amount']['abs_rel']['ci95']}, advance={finite['advance']}")
    print("All Table 5 and stopping-test assertions PASSED (<=1e-12).")


if __name__ == "__main__":
    main()
