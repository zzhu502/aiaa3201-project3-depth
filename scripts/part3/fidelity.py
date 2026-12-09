"""Compare GPU and reference CPU blur on all 604 registered development RGB images."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import torch

from scripts.part3.engine import PureTRTBackend
from scripts.part3.render import DeviceBlur
from scripts.shared.blur import blur_weight, composite, make_blurred_rgb
from scripts.shared.files import ASSET_ROOT
from scripts.shared.nyu_data import DATA_PATH, read_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="D0 TensorRT plan")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--measurements", type=Path, default=ASSET_ROOT / "evidence/measurements.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-archived", action="store_true", help="Require byte equality to the original machine-specific D0 outputs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    with ZipFile(args.measurements) as archive:
        ids = json.loads(archive.read("freeze.json"))["quality_ids"]
        checks = {r["id"]: r for r in json.loads(archive.read("quality.json"))["quality"] if r["method"] == "D0_GPU"}
    if set(ids) != set(checks) or len(ids) != len(checks) or len(ids) != 604:
        raise ValueError("Incomplete development panel")
    changed = above_one = max_dn = matches = 0
    with h5py.File(args.data, "r") as ds, torch.inference_mode():
        net = PureTRTBackend(args.plan)
        pipeline = DeviceBlur(net)
        for idx in ids:
            rgb = read_rgb(ds, idx)
            image = pipeline(rgb)
            depth = net.read_depth()
            reference = composite(rgb, make_blurred_rgb(rgb), blur_weight(depth))
            delta = np.abs(image.astype(np.int16) - reference)
            changed += int(np.count_nonzero(delta))
            above_one += int(np.count_nonzero(delta > 1))
            max_dn = max(max_dn, int(delta.max()))
            hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in
                      [("depth_sha256", depth), ("output_sha256", image), ("reference_sha256", reference)]}
            match = all(checks[idx][k] == digest for k, digest in hashes.items())
            if args.require_archived and not match:
                raise ValueError(f"Archival depth or RGB differs at development ID {idx}")
            matches += int(match)
    result = {"images": len(ids), "channels": len(ids) * 480 * 640 * 3, "changed": changed,
              "above_one": above_one, "max_dn": max_dn, "all_three_archival_hashes_match": matches}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
