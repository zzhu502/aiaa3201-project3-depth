"""Build and validate a fixed-grid TensorRT FP16 engine from frozen UniDepth weights."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
from types import MethodType

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from scripts.part3.engine import PureTRTBackend
from scripts.shared.files import ASSET_ROOT, read_json, sha256_file, staged_directory
from scripts.shared.unidepth import checked_weights

IMG_SHAPE = (480, 640)
GRID_SIZES = {"d0": (490, 644), "c0": (434, 574)}


def filter_matrix(src: int, dst: int) -> torch.Tensor:
    impulse = torch.eye(src).reshape(src, 1, 1, src).expand(src, 1, 2, src).contiguous()
    return F.interpolate(impulse, size=(2, dst), mode="bilinear", align_corners=False, antialias=True)[:, 0, 0, :].T.contiguous()


def explicit_camera(self, cls_tokens, features, pos_embed, original_shapes, rays_gt):
    k = self.camera_layer(features=features, cls_tokens=cls_tokens, pos_embed=pos_embed)
    fx, fy, cx, cy = [k[:, j : j + 1].reshape(1, 1, 1, 1) for j in range(4)]
    rays = torch.cat(
        ((self.pixel_grid[:, 0:1] - cx) / fx, (self.pixel_grid[:, 1:2] - cy) / fy, self.pixel_grid[:, 2:3]),
        dim=1,
    )
    rays = rays / torch.norm(rays, dim=1, keepdim=True).clamp_min(1e-5)
    z = fx * 0
    matrix = torch.cat((fx, z, cx, z, fy, cy, z, z, z + 1), dim=1).reshape(1, 3, 3)
    return matrix, rays.flatten(2).transpose(1, 2)


def restore_fp32(graph) -> dict:
    from onnx import TensorProto as T, numpy_helper

    counts = {"constants": 0, "casts": 0, "type_annotations": 0}

    def ensure(t):
        if t.data_type == T.DOUBLE:
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), name=t.name))
            counts["constants"] += 1

    for t in graph.graph.initializer:
        ensure(t)
    for n in graph.graph.node:
        for a in n.attribute:
            if a.HasField("t"):
                ensure(a.t)
            if n.op_type == "Cast" and a.name == "to" and a.i == T.DOUBLE:
                a.i = T.FLOAT
                counts["casts"] += 1
    for v in [*graph.graph.input, *graph.graph.value_info, *graph.graph.output]:
        if v.type.tensor_type.elem_type == T.DOUBLE:
            v.type.tensor_type.elem_type = T.FLOAT
            counts["type_annotations"] += 1
    return counts


def verify_and_load_backbone():
    from safetensors.torch import load_file
    from unidepth.models.unidepthv2.export import UniDepthV2ONNX

    folder = checked_weights()
    config = read_json(folder / "config.json")
    config["training"]["export"] = True
    backbone = UniDepthV2ONNX(config)
    backbone.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    return backbone


class BaseExportGraph(nn.Module):
    def __init__(self, size):
        super().__init__()
        from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD
        from unidepth.utils.coordinate import coords_grid

        self.size = size
        self.backbone = verify_and_load_backbone()
        self.register_buffer("mean", torch.tensor(IMAGENET_DATASET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_DATASET_STD).view(1, 3, 1, 1))
        self.register_buffer("wy", filter_matrix(size[0], size[0] // 14))
        self.register_buffer("wx", filter_matrix(size[1], size[1] // 14))
        enc = self.backbone.pixel_encoder
        dummy = torch.empty(1, (size[0] // 14) * (size[1] // 14) + 1, enc.embed_dim)
        enc.register_buffer("fixed_pos", enc.interpolate_pos_encoding(dummy, *size).detach())

        def fixed_pos(this, x, w, h):
            return this.fixed_pos.to(x.dtype)

        enc.interpolate_pos_encoding = MethodType(fixed_pos, enc)
        dec = self.backbone.pixel_decoder
        dec.register_buffer("pixel_grid", coords_grid(1, *size, homogeneous=True))
        dec.run_camera = MethodType(explicit_camera, dec)

    def resize_rays(self, flat_tensor, old, new, antialias=True, mode="bilinear"):
        assert antialias and mode == "bilinear"
        a = flat_tensor.reshape(1, self.size[0], self.size[1], -1).permute(0, 3, 1, 2)
        a = self.wy.to(a.dtype) @ a @ self.wx.T.to(a.dtype)
        return a.flatten(2).transpose(1, 2).contiguous()

    @contextmanager
    def export_filters(self):
        from unidepth.models.unidepthv2 import decoder

        original = decoder.flat_interpolate
        decoder.flat_interpolate = self.resize_rays
        try:
            yield
        finally:
            decoder.flat_interpolate = original

    def forward(self, rgb):
        x = F.interpolate((rgb / 255.0 - self.mean) / self.std, size=self.size, mode="bilinear", align_corners=False)
        points, _, _ = self.backbone(x)
        return F.interpolate(points[:, 2:3], size=IMG_SHAPE, mode="bilinear", align_corners=False)


def build_trt_plan(onnx_path: Path, plan_path: Path, workspace_mib: int = 128) -> dict:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * (1 << 20))
    cfg.builder_optimization_level = 3
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.set_flag(trt.BuilderFlag.FP16)
    t0 = time.monotonic()
    data = builder.build_serialized_network(network, cfg)
    if data is None:
        raise RuntimeError(f"TensorRT failed to build engine from {onnx_path}")
    tmp = plan_path.with_suffix(".partial")
    tmp.write_bytes(bytes(data))
    tmp.replace(plan_path)
    elapsed = time.monotonic() - t0
    rt = trt.Runtime(logger)
    engine = rt.deserialize_cuda_engine(plan_path.read_bytes())
    return {
        "trt_version": trt.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "workspace_mib": workspace_mib,
        "build_seconds": elapsed,
        "plan_bytes": plan_path.stat().st_size,
        "plan_sha256": sha256_file(plan_path),
        "onnx_sha256": sha256_file(onnx_path),
        "device_memory_bytes": int(engine.device_memory_size_v2),
    }


def build_engine(rgb, mode, out):
    import onnx
    import onnxruntime as ort
    from onnxsim import simplify

    if rgb.shape != (480, 640, 3):
        raise ValueError("Expected a 480x640 RGB image")
    inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)

    torch.set_num_threads(3)
    model = BaseExportGraph(GRID_SIZES[mode]).eval()
    raw_onnx = out / "default.raw.onnx"
    onnx_path = out / "default.onnx"
    plan_path = out / "default.plan"

    with torch.no_grad(), model.export_filters():
        ref = model(torch.from_numpy(inp)).numpy()
        torch.onnx.export(
            model,
            torch.from_numpy(inp),
            str(raw_onnx),
            opset_version=18,
            input_names=["rgb"],
            output_names=["depth_m"],
            do_constant_folding=True,
        )
    graph = onnx.load(str(raw_onnx))
    repairs = restore_fp32(graph)
    graph, ok = simplify(graph, check_n=0, skip_fuse_bn=True, skipped_optimizers=["eliminate_duplicate_initializer"])
    assert ok
    onnx.checker.check_model(graph)
    onnx.save(graph, str(onnx_path))
    raw_onnx.unlink(missing_ok=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["depth_m"], {"rgb": inp})[0]
    np.testing.assert_allclose(ort_out, ref, rtol=4e-4, atol=4e-4)

    build_info = build_trt_plan(onnx_path, plan_path, workspace_mib=128)

    with torch.inference_mode():
        trt_out = PureTRTBackend(plan_path)(rgb)
    ref_2d = ref[0, 0]
    error = float(np.mean(np.abs(trt_out - ref_2d) / np.maximum(ref_2d, 1e-6)))
    if not np.isfinite(trt_out).all() or trt_out.min() <= 0 or error >= 0.02:
        raise ValueError(f"Unexpected TensorRT depth difference: {error}")
    receipt = {"mode": mode, "network_input": GRID_SIZES[mode], "build": build_info,
               "fp32_repairs": repairs, "ort_max_abs_m": float(np.max(np.abs(ort_out - ref))),
               "trt_mean_relative_error": error}
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ASSET_ROOT / "examples/input.png")
    parser.add_argument("--mode", choices=GRID_SIZES, default="d0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        rgb = np.asarray(image.convert("RGB"))
    with staged_directory(args.output) as out:
        build_engine(rgb, args.mode, out)


if __name__ == "__main__":
    main()
