"""Batch-one runtime for a locally built D0 or C0 TensorRT plan."""
from pathlib import Path

import numpy as np
import torch


def host_rgb_tensor(rgb):
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 480x640 RGB uint8")
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32))


class PureTRTBackend:
    """Static TensorRT FP16 engine runner for unmodified UniDepthV2 ViT-S (D0 or C0)."""

    def __init__(self, plan_path: Path):
        import tensorrt as trt

        torch.set_num_threads(2)
        self.plan_path = Path(plan_path)
        logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT plan: {self.plan_path}")
        self.context = self.engine.create_execution_context()
        for name, shape in (("rgb", (1, 3, 480, 640)), ("depth_m", (1, 1, 480, 640))):
            assert tuple(self.engine.get_tensor_shape(name)) == shape, f"Unexpected shape for {name}"
            assert self.engine.get_tensor_dtype(name) == trt.float32, f"Unexpected dtype for {name}"
        self.x = torch.empty((1, 3, 480, 640), device="cuda", dtype=torch.float32)
        self.y = torch.empty((1, 1, 480, 640), device="cuda", dtype=torch.float32)
        if not (self.context.set_tensor_address("rgb", self.x.data_ptr())
                and self.context.set_tensor_address("depth_m", self.y.data_ptr())):
            raise RuntimeError(f"Could not bind engine tensors: {self.plan_path}")
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())

    def enqueue(self, rgb):
        host = host_rgb_tensor(rgb)
        with torch.cuda.stream(self.stream):
            self.x.copy_(host)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError(f"TensorRT execute_async_v3 failed for {self.plan_path}")

    def read_depth(self):
        with torch.cuda.stream(self.stream):
            return self.y[0, 0].cpu().numpy()

    def __call__(self, rgb):
        self.enqueue(rgb)
        return self.read_depth()
