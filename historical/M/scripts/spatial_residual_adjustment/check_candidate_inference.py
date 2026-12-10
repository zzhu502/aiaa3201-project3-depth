"""Exercise the sealed development candidate through the RGB inference entry point."""

import hashlib

import h5py
import numpy as np

from run_development import ADJUSTMENT, FINAL, spatial, torch
import evaluate_nyu_spatial_residual_independent as evaluator
from extract_nyu_spatial_residual_independent import BASELINE
from nyu_data import DATA_PATH, load_nyu_splits
from run_nyu_scale_tradeoff import save_json


def main():
    directory = ADJUSTMENT / "candidate_development_only"
    manifest = spatial.read_json(directory / "completion.json")
    assert manifest["status"] == "frozen_development_candidate"
    evaluator.verify_artifacts(directory, manifest["artifacts_sha256"])
    development = load_nyu_splits()["development"]
    original, _ = evaluator.read_frozen(FINAL, development)
    config = spatial.read_json(directory / "model.json")
    assert config["scope"] == "development_only" and config["strength"] == .75
    assert config["source_fitted_model_sha256"] == spatial.sha256_file(FINAL / "model.json")
    assert all(config[key] == value for key, value in original.items() if key != "strength")
    assert config["weights_sha256"] == manifest["artifacts_sha256"][config["weights"]]

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(False)
    baseline = spatial.read_json(BASELINE / "run_info.json")
    base_model = evaluator.load_frozen_model(baseline)
    head = evaluator.load_head(directory, config)
    records = []
    with h5py.File(DATA_PATH, "r") as source:
        for position in (0, len(development) // 2, len(development) - 1):
            index = int(development[position])
            rgb = evaluator.read_rgb(source, index)
            raw, original_depth, camera, _ = evaluator.predict(base_model, head, original, rgb)
            adjusted_raw, adjusted_depth, adjusted_camera, _ = evaluator.predict(base_model, head, config, rgb)
            assert np.array_equal(raw, adjusted_raw) and camera == adjusted_camera
            historical = np.load(BASELINE / "predictions" / f"{index:06d}.npy", allow_pickle=False)
            assert np.array_equal(raw, historical)
            start = raw.astype(np.float64) * camera
            expected = start * np.power(original_depth / start, .75)
            assert np.allclose(adjusted_depth, expected, rtol=1e-15, atol=0.)
            assert np.max(np.abs(adjusted_depth - original_depth)) > 0.
            records.append({"python_index": index, "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                            "rgb_only_candidate_meters_sha256": hashlib.sha256(adjusted_depth.tobytes()).hexdigest(),
                            "original_vs_candidate_max_depth_difference_m": float(np.max(np.abs(adjusted_depth - original_depth)))})
    save_json(ADJUSTMENT / "confirmation/candidate_inference_readback.json", {
        "status": "passed", "model_sha256": manifest["artifacts_sha256"]["model.json"],
        "methods": "Pinned RGB base inference; only the spatial exponent strength changes from 1 to .75.",
        "data_access": "Three official development RGB images, without GT.", "samples": records,
    })
    print("Validated the sealed .75 candidate using the original RGB-only inference entry point.", flush=True)


if __name__ == "__main__":
    main()
