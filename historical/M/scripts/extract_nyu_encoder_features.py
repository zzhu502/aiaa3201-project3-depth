"""Cache final-block features from the frozen UniDepthV2 NYU inference path."""

import argparse
import hashlib
import inspect
import io
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

import h5py
import numpy as np

from inspect_unidepth_sample import MANIFEST_PATH, read_json, sha256_file
from nyu_data import DATA_PATH, ROOT, SAMPLE_COUNT, SPLIT_PATH, load_nyu_splits
from nyu_runtime import require_runtime
from run_unidepth_nyu import array_sha256
from run_nyu_scale_tradeoff import BASE, read_rows, save_json


FEATURE_CACHE = BASE / "encoder_semantic_development"
EMBEDDING_DIM = 768
FEATURE_DESCRIPTION = "Final DINOv2 block: unit-L2 CLS concatenated with unit-L2 spatial mean of patch tokens"
BASELINE_DIR = BASE / "development_baseline"


def load_frozen_model(baseline):
    require_runtime()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from unidepth.models import UniDepthV2

    manifest = read_json(MANIFEST_PATH)
    repo = ROOT / manifest["source_code"]["local_directory"]
    checkpoint = ROOT / manifest["checkpoint"]["local_directory"]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != manifest["source_code"]["commit"] or commit != baseline["source_commit"]:
        raise ValueError("UniDepth source commit differs from the baseline.")
    subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=True)
    expected_module = repo / "unidepth/models/unidepthv2/unidepthv2.py"
    if Path(inspect.getfile(UniDepthV2)).resolve() != expected_module.resolve():
        raise ValueError("UniDepthV2 was imported from a different source.")
    if manifest["checkpoint"]["revision"] != baseline["checkpoint_revision"]:
        raise ValueError("Checkpoint revision differs from the baseline.")
    for item in manifest["checkpoint"]["files"]:
        path = checkpoint / item["name"]
        if (path.stat().st_size != item["bytes"]
                or sha256_file(path) != item["sha256"]
                or baseline["checkpoint_sha256"][item["name"]] != item["sha256"]):
            raise ValueError(f"Checkpoint mismatch: {item['name']}")
    if not torch.cuda.is_available():
        raise RuntimeError("The pinned UniDepthV2 inference path requires CUDA.")
    torch.backends.cuda.matmul.allow_tf32 = baseline["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = baseline["cudnn_allow_tf32"]
    torch.backends.cudnn.benchmark = baseline["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = baseline["cudnn_deterministic"]
    config = read_json(checkpoint / "config.json")
    model = UniDepthV2.from_pretrained(str(checkpoint), config=config, local_files_only=True,
                                     map_location="cpu", strict=True)
    return model.eval().requires_grad_(False).to("cuda:0")


def infer_with_embedding(model, rgb, expected_input, *, extract_embedding=True):
    """Use the regular depth pass and pool the encoder output in the same pass."""
    import torch
    from torch.nn import functional as F

    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected full-frame uint8 RGB with shape (480, 640, 3).")
    observations = []

    def collect(_encoder, args, output):
        tensor = args[0]
        observed = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                    "cuda_autocast_enabled": bool(torch.is_autocast_enabled()),
                    "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda"))}
        if observed != expected_input:
            raise RuntimeError(f"Encoder input differs from the baseline: {observed}")
        embedding = None
        if extract_embedding:
            patches, class_tokens = output
            cls = class_tokens[-1]
            last = patches[-1]
            if cls.shape != (1, 1, 384) or last.ndim != 4 or last.shape[-1] != 384:
                raise RuntimeError("Unexpected final DINOv2 block shape.")
            cls = F.normalize(cls[0, 0].float(), dim=0)
            pooled = F.normalize(last[0].float().mean(dim=(0, 1)), dim=0)
            embedding = torch.cat((cls, pooled))
        observations.append(embedding)

    hook = model.pixel_encoder.register_forward_hook(collect)
    try:
        inputs = torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).contiguous()
        with torch.inference_mode():
            outputs = model.infer(inputs)
    finally:
        hook.remove()
    if len(observations) != 1 or outputs["depth"].shape != (1, 1, 480, 640):
        raise RuntimeError("Unexpected encoder calls or depth shape.")
    depth = outputs["depth"][0, 0].float().cpu().numpy().copy()
    embedding = observations[0].cpu().numpy().copy() if extract_embedding else None
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("Invalid RGB-only metric prediction.")
    if extract_embedding and (
        embedding.shape != (EMBEDDING_DIM,) or not np.isfinite(embedding).all()
        or not np.allclose(np.linalg.norm(embedding.reshape(2, 384), axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid frozen-encoder embedding.")
    return depth, embedding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(f"Use --execute to cache development-only features in {FEATURE_CACHE}")
        return
    if FEATURE_CACHE.exists():
        raise FileExistsError(FEATURE_CACHE)
    started = time.perf_counter()
    baseline = read_json(BASELINE_DIR / "run_info.json")
    rows = read_rows("development")
    indices = [int(row["python_index"]) for row in rows]
    if indices != load_nyu_splits()["development"].tolist() or indices != baseline["python_indices"]:
        raise ValueError("Development indices differ from the official split or baseline.")
    model = load_frozen_model(baseline)
    import torch

    embeddings, hashes = [], []
    depth_matches, max_disagreement = 0, 0.0
    expected = baseline["network_input"]
    FEATURE_CACHE.mkdir(exist_ok=False)
    with h5py.File(DATA_PATH, "r") as dataset:
        images = dataset["images"]
        if images.shape != (SAMPLE_COUNT, 3, 640, 480) or images.dtype != np.uint8:
            raise ValueError("Unexpected NYU RGB storage.")

        def get_rgb(index):
            return np.ascontiguousarray(images[index].transpose(2, 1, 0))

        warm_rgb = get_rgb(indices[0])
        for _ in range(3):
            infer_with_embedding(model, warm_rgb, expected)
        torch.cuda.reset_peak_memory_stats()
        for index, row in zip(indices, rows):
            rgb = get_rgb(index)
            digest = array_sha256(rgb)
            if digest != row["rgb_array_sha256"]:
                raise ValueError(f"RGB hash mismatch for development index {index}.")
            depth, embedding = infer_with_embedding(model, rgb, expected)
            # Recreate the baseline NPY byte format to verify without rereading its cache.
            buffer = io.BytesIO()
            np.save(buffer, depth, allow_pickle=False)
            if hashlib.sha256(buffer.getbuffer()).hexdigest() == row["prediction_sha256"]:
                depth_matches += 1
            else:
                cached = np.load(BASELINE_DIR / "predictions" / f"{index:06d}.npy", allow_pickle=False)
                max_disagreement = max(max_disagreement, float(np.max(np.abs(depth - cached))))
            embeddings.append(embedding)
            hashes.append(digest)
            if len(embeddings) % 100 == 0:
                print(f"Frozen embeddings {len(embeddings)}/{len(indices)}", flush=True)
    cache_path = FEATURE_CACHE / "embeddings.npz"
    np.savez_compressed(cache_path, indices=indices, rgb_sha256=hashes, embeddings=np.stack(embeddings))
    save_json(FEATURE_CACHE / "summary.json", {
        "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": "development", "images": len(indices), "embedding_dim": EMBEDDING_DIM,
        "feature_description": FEATURE_DESCRIPTION, "encoder_frozen": True, "rgb_only": True,
        "network_input": expected, "depth_npy_hash_matches": depth_matches,
        "max_cached_depth_difference_m": max_disagreement,
        "source_commit": baseline["source_commit"],
        "checkpoint_revision": baseline["checkpoint_revision"],
        "checkpoint_sha256": baseline["checkpoint_sha256"],
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in (
            Path(__file__).resolve(), BASELINE_DIR / "per_image_metrics.csv",
            BASELINE_DIR / "run_info.json", SPLIT_PATH, MANIFEST_PATH)},
        "embeddings_sha256": sha256_file(cache_path),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "wall_seconds": time.perf_counter() - started,
    })
    print(f"Saved {len(indices)} embeddings, cached depth exact matches {depth_matches}/{len(indices)}.",
          flush=True)


if __name__ == "__main__":
    main()
