"""Compute and score the quarter-resolution Middlebury SGBM baseline."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np

from scripts.shared.files import ROOT, staged_directory


def read_pfm(path):
    with path.open("rb") as stream:
        def field():
            for line in stream:
                line = line.strip()
                if line and not line.startswith(b"#"):
                    return line
            raise ValueError(f"Incomplete PFM header in {path}")

        if field() != b"Pf":
            raise ValueError(f"Expected a grayscale PFM in {path}")
        width, height = map(int, field().split())
        scale = float(field())
        if scale == 0:
            raise ValueError(f"Invalid PFM scale in {path}")
        values = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
    return np.flipud(values.reshape(height, width)).astype(np.float64)


def region_scores(gt, disparity, valid, mask):
    if gt.shape != disparity.shape or mask is None or mask.shape != gt.shape:
        raise ValueError("Middlebury image, disparity and mask dimensions must match")
    if not np.isin(mask, [0, 128, 255]).all() or not np.array_equal(~np.isfinite(gt), mask == 0):
        raise ValueError("Unexpected Middlebury ground-truth mask")
    known = np.isfinite(gt) & (gt > 0)
    regions = {"all": known, "nonocc": known & (mask == 255), "occ_only": known & (mask == 128)}
    results = {}
    for name, region in regions.items():
        common = region & valid
        n, m = int(region.sum()), int(common.sum())
        if not m:
            raise ValueError(f"No valid predictions in {name}")
        error = np.abs(disparity[common] - gt[common])
        bad = int((error > 0.5).sum())
        results[name] = dict(gt_pixels=n, valid_prediction_pixels=m, coverage_pct=100 * m / n,
                             invalid_pct=100 * (n-m) / n, mae_px=float(error.mean()),
                             rmse_px=float(np.sqrt(np.mean(error**2))), bad_valid_pct=100 * bad / m,
                             bad_plus_invalid_pct=100 * (bad+n-m) / n)
    return results


def process(scene, out):
    calib = dict(line.split("=", 1) for line in (scene / "calib.txt").read_text().splitlines() if line.strip())
    focal = float(calib["cam0"].lstrip("[").split()[0])
    baseline_m, offset = float(calib["baseline"]) / 1000, float(calib["doffs"])
    shape = int(calib["height"]), int(calib["width"])
    gray = []
    for side in ("im0", "im1"):
        bgr = cv2.imread(str(scene / f"{side}.png"))
        if bgr is None or bgr.shape[:2] != shape:
            raise ValueError(f"{scene.name}: invalid {side}.png")
        gray.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    count = (int(calib["ndisp"]) + 15) // 16 * 16
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=count, blockSize=5,
                                    P1=200, P2=800, disp12MaxDiff=1, preFilterCap=31,
                                    uniquenessRatio=10, speckleWindowSize=0, speckleRange=0,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    start = perf_counter()
    fixed = matcher.compute(*gray)
    elapsed = 1000 * (perf_counter() - start)
    disp = fixed.astype(np.float32) / 16
    valid = np.isfinite(disp) & (disp >= 0) & (disp + offset > 0)
    depth = np.full(shape, np.nan, np.float32)
    depth[valid] = focal * baseline_m / (disp[valid] + offset)
    gt = read_pfm(scene / "disp0GT.pfm")
    mask = cv2.imread(str(scene / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    scores = region_scores(gt, disp, valid, mask)
    out.mkdir()
    for name, array in [("disparity_px", disp), ("valid_mask", valid), ("depth_m", depth)]:
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    image = cv2.applyColorMap(np.uint8(255 * np.clip(disp / count, 0, 1)), cv2.COLORMAP_TURBO)
    image[~valid] = 0
    if not cv2.imwrite(str(out / "disparity.png"), image):
        raise OSError(f"Cannot write {out}/disparity.png")
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return {"scene": scene.name, **scores["all"], "sgbm_ms": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/middlebury/MiddEval3/trainingQ")
    parser.add_argument("--scene", help="One scene name; the default scores all trainingQ scenes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenes = sorted(f.parent for f in args.data.glob("*/calib.txt"))
    if args.scene:
        scenes = [s for s in scenes if s.name == args.scene]
    if not scenes:
        parser.error("No matching Middlebury scene with calib.txt")
    cv2.setNumThreads(4)
    with staged_directory(args.output) as out:
        rows = [process(scene, out / scene.name) for scene in scenes]
        with (out / "per_scene.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        summary = {k: fmean(row[k] for row in rows) for k in ("mae_px", "coverage_pct")}
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} scenes, MAE {summary['mae_px']:.3f} px, coverage {summary['coverage_pct']:.3f}%")


if __name__ == "__main__":
    main()
