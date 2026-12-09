"""Separable Gaussian and depth-weighted compositing on the frozen TensorRT stream."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from scripts.part3.engine import PureTRTBackend
from scripts.shared.blur import BLUR_SIGMA_PX, BLUR_TRUNCATE, SHARP_LIMIT_M, TRANSITION_M


def reflected_indices(length, radius, device):
    # Half-sample symmetry repeats the outermost pixel at each end.
    idx = torch.arange(-radius, length + radius, device=device)
    return torch.where(idx < 0, -idx - 1, torch.where(idx >= length, 2 * length - idx - 1, idx))


class DeviceBlur:
    """One serial batch-one pipeline. Every call returns independent host RGB storage."""

    def __init__(self, net: PureTRTBackend):
        self.net = net
        self.radius = int(BLUR_SIGMA_PX * BLUR_TRUNCATE + 0.5)
        offsets = np.arange(-self.radius, self.radius + 1, dtype=np.float64)
        weights = np.exp(-0.5 * (offsets / BLUR_SIGMA_PX) ** 2)
        with torch.cuda.stream(net.stream):
            kernel = torch.as_tensor((weights / weights.sum()).astype(np.float32), device=net.x.device)
            self.vertical = kernel.view(1, 1, -1, 1)
            self.horizontal = kernel.view(1, 1, 1, -1)
            self.rows = reflected_indices(480, self.radius, net.x.device)
            self.cols = reflected_indices(640, self.radius, net.x.device)

    def finish(self):
        net = self.net
        with torch.cuda.stream(net.stream), torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=True, allow_tf32=False
        ):
            # Treat the three planes as a batch; both passes use the same 49 taps.
            planes = net.x.view(3, 1, 480, 640)
            blurred = F.conv2d(planes.index_select(2, self.rows), self.vertical)
            blurred = F.conv2d(blurred.index_select(3, self.cols), self.horizontal)
            t = ((net.y - SHARP_LIMIT_M) / TRANSITION_M).clamp_(0, 1)
            weight = t * t * (3 - 2 * t)
            colors = torch.lerp(planes, blurred, weight).round_().clamp_(0, 255).to(torch.uint8)
            return colors[:, 0].permute(1, 2, 0).contiguous().cpu().numpy()

    def __call__(self, rgb):
        self.net.enqueue(rgb)
        return self.finish()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("--depth", type=Path, help="Optional new .npy metric depth file")
    parser.add_argument("--plan", required=True, type=Path, help="TensorRT plan built for this GPU")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or (args.depth and args.depth.suffix.lower() != ".npy"):
        parser.error("Use .png for RGB and .npy for optional depth")
    paths = [args.output] + ([args.depth] if args.depth else [])
    if any(p.exists() for p in paths):
        parser.error("Choose new output file names")
    with Image.open(args.input) as src:
        rgb = np.ascontiguousarray(src.convert("RGB"))
    with torch.inference_mode():
        pipeline = DeviceBlur(PureTRTBackend(args.plan))
        image = pipeline(rgb)
        for p in paths:
            p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(args.output)
        if args.depth:
            np.save(args.depth, pipeline.net.read_depth(), allow_pickle=False)


if __name__ == "__main__":
    main()
