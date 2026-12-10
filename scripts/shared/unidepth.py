"""Load the pinned, unmodified RGB-only UniDepthV2 ViT-S baseline."""
import inspect
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.shared.files import ROOT, read_json, sha256_file

MANIFEST = read_json(ROOT / "environment/unidepth-checkpoint.json")
UPSTREAM = ROOT / MANIFEST["source_code"]["local_directory"]
sys.path.insert(0, str(UPSTREAM))


def checked_weights():
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if commit != MANIFEST["source_code"]["commit"]:
        raise ValueError(f"Unexpected UniDepth commit: {commit}")
    subprocess.run(["git", "-C", str(UPSTREAM), "diff", "--quiet", "HEAD", "--"], check=True)
    folder = ROOT / MANIFEST["checkpoint"]["local_directory"]
    for item in MANIFEST["checkpoint"]["files"]:
        if sha256_file(folder / item["name"]) != item["sha256"]:
            raise ValueError(f"Weight digest mismatch: {item['name']}")
    return folder


def load_unmodified_unidepth():
    """Load unmodified UniDepthV2 ViT-S weights after verifying upstream commit & SHA-256."""
    torch.set_num_threads(2)
    from unidepth.models import UniDepthV2

    cp_dir = checked_weights()
    if Path(inspect.getfile(UniDepthV2)).resolve() != (UPSTREAM / "unidepth/models/unidepthv2/unidepthv2.py").resolve():
        raise ValueError("UniDepthV2 imported from an unexpected installation")

    warnings.filterwarnings("ignore", message="!! self.resolution_level not set.*")
    model = (
        UniDepthV2.from_pretrained(
            str(cp_dir),
            config=read_json(cp_dir / "config.json"),
            local_files_only=True,
            map_location="cpu",
            strict=True,
        )
        .eval()
        .to("cuda:0")
    )
    return model


class NativeInferBackend:
    """Official upstream UniDepthV2.infer(rgb) at default (490x644) or low (434x574) resolution."""

    def __init__(self, resolution_level: int | None = None):
        self.model = load_unmodified_unidepth()
        self.resolution_level = resolution_level
        if resolution_level is None:
            if hasattr(self.model, "resolution_level"):
                delattr(self.model, "resolution_level")
        else:
            self.model.resolution_level = int(resolution_level)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        out = self.model.infer(x)["depth"][0, 0].detach().float().cpu().numpy()
        return np.ascontiguousarray(out, dtype=np.float32)


class NativeDepthOnlyBackend(NativeInferBackend):
    """The N0-single control: native FP16 forward with only host metric depth as output."""

    def __init__(self):
        super().__init__()
        from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD

        self.mean = torch.tensor(IMAGENET_DATASET_MEAN, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_DATASET_STD, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected 480 x 640 uint8 RGB")
        x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().unsqueeze(0).to("cuda")
        depth = self.predict_device_rgb(x)
        return np.ascontiguousarray(depth[0, 0].cpu().numpy(), dtype=np.float32)

    def predict_device_rgb(self, x):
        """Predict metric depth from a device NCHW RGB tensor in the raw 0–255 range."""
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            x = (x.float() / 255.0 - self.mean) / self.std
            x = F.interpolate(x, size=(490, 644), mode="bilinear", align_corners=False)
            _, outputs = self.model.encode_decode({"image": x, "camera": None}, image_metas=[])
            depth = F.interpolate(outputs["points"][:, -1:], size=(480, 640),
                                  mode=self.model.interpolation_mode, align_corners=False)
        return depth.detach().float()
