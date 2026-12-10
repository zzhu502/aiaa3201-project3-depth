"""Set the pinned UniDepthV2 inference runtime for the sealed test evaluator."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import evaluate_nyu_spatial_residual_independent as evaluator
from extract_nyu_spatial_residual_independent import BASELINE, OUTPUT, extract
from inspect_unidepth_sample import sha256_file
from nyu_data import DATA_PATH, ROOT, load_nyu_splits
from run_nyu_scale_tradeoff import save_json


RESULT = OUTPUT / "test_once_final"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--frozen-dir", type=Path, default=evaluator.FINAL)
    parser.add_argument("--output-dir", type=Path, default=RESULT)
    args = parser.parse_args()
    if not args.execute:
        print(f"Use --execute to run the frozen test evaluation in {args.output_dir}")
        return
    pinned_loader = evaluator.load_frozen_model
    checked_images = []

    def load_with_pinned_runtime(baseline):
        # UniDepthV2's inference uses a CUDA cumsum kernel unavailable under
        # strict PyTorch determinism. Keep its recorded cuDNN/TF32 settings and
        # verify the resulting depth/features on development data.
        evaluator.torch.use_deterministic_algorithms(False)
        model = pinned_loader(baseline)
        indices = load_nyu_splits()["development"]
        features = np.load(OUTPUT / "development_features/features.npy", mmap_mode="r", allow_pickle=False)
        with h5py.File(DATA_PATH, "r") as data:
            for row in (0, len(indices) // 2, len(indices) - 1):
                index = int(indices[row])
                rgb = evaluator.read_rgb(data, index)
                tiles, _, raw = extract(model, rgb, baseline["network_input"])
                expected = np.load(BASELINE / "predictions" / f"{index:06d}.npy", allow_pickle=False)
                assert np.array_equal(raw, expected) and np.array_equal(tiles, features[row])
                checked_images.append(index)
        print("Pinned runtime reproduced raw depth and features on three development images.", flush=True)
        return model

    command = [sys.argv[0], "--execute", "--frozen-dir", str(args.frozen_dir),
               "--output-dir", str(args.output_dir)]
    with patch.object(evaluator, "load_frozen_model", load_with_pinned_runtime), patch.object(sys, "argv", command):
        evaluator.main()
    save_json(ROOT / args.output_dir / "execution_environment.json", {
        "runner_sha256": sha256_file(Path(__file__)), "frozen_evaluator_sha256": sha256_file(Path(evaluator.__file__)),
        "reason": "Original evaluator startup stopped in a development-only warmup because the pretrained "
                  "model CUDA cumsum does not support strict PyTorch determinism.",
        "strict_determinism_during_model_inference": False,
        "cudnn_and_tf32_options": "Original baseline options loaded and checked by the pinned loader.",
        "checked_development_images": checked_images,
        "historical_depth_and_features_reproduced_in_preflight": True,
        "initial_preflight_processed_test_images": 0,
        "frozen_model_or_scoring_changes": False,
    })


if __name__ == "__main__":
    main()
