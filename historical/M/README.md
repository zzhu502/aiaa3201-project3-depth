# M · Spatial calibration of frozen UniDepthV2

M is the team's historical extension of global scale calibration (B). B multiplies every depth by the same development-fitted constant. M predicts an image scale from the backbone's estimated focal length, then applies a bounded log-depth residual from a 5,507-parameter head on frozen image features. The submitted Part 3 method is E. [Main report reproduction guide](../../README.md)

## Development and test evidence

The development comparison gives every image one vote in five scene-disjoint folds (795 images, 249 scenes).

| Method | AbsRel | RMSE (m) | δ₁ |
|---|---:|---:|---:|
| Strict B | 0.10414 | 0.41795 | 89.81% |
| Focal scale | 0.09869 | 0.40582 | 91.92% |
| Focal scale + residual, α = 0.75 | 0.09019 | 0.38389 | 93.00% |

M had higher AbsRel than focal scaling alone on 275 development images. On a separate panel of 24 development images, mean RGB-to-depth latency rose from 24.56 to 28.46 ms on an RTX 4060 Ti. The team inspected test diagnostics for α = 1 before selecting 0.75 on the development folds. The frozen M subsequently scored 0.08606 AbsRel, 0.34734 m RMSE and 93.64% δ₁ on those same 654 test images. Those measurements have retrospective scope. [Development records](reports/nyu_ablation/development) · [Historical evaluation](reports/nyu_test_075)

From this directory, the following command uses Python's standard library. It verifies the saved model and weights against their seal, matches the development and test image identities, and recomputes the means and regression count from the per-image records.

~~~bash
python scores.py
~~~

## Run the frozen model on an RGB image

Use Linux or WSL2, Python 3.10 and an NVIDIA CUDA device for backbone inference and training. From the repository root, activate the Linux depth environment described in the main README. The following setup shares the repository's pinned inputs with the original source layout. The two links are created once in a fresh checkout.

~~~bash
python -m scripts.shared.prepare sources
python -m scripts.shared.prepare unidepth
export PYTHONPATH="$PWD/third_party/UniDepth${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
cd historical/M
ln -s ../../third_party third_party
ln -s ../../data data
python -B scripts/project3_final/infer_single.py --input ../../examples/input.png --model-dir frozen --output-dir outputs/sample
~~~

The command writes raw and calibrated metric depth, matched blur images and their hashes. It accepts a 480 × 640 RGB PNG. The original calibration configuration and residual weights are included. The backbone is retrieved from the public checkpoint at its pinned revision. [Frozen head and seal](frozen) · [Historical Linux wheel lock](environment/unidepth-linux-lock.txt)

## Refit, freeze, infer and score

Run `python -m scripts.shared.prepare nyu` from the repository root to install the official NYU data and split. Then run these commands from this study directory in the same environment.

~~~bash
run_dir=outputs/reproduction
python -B scripts/project3_final/reproduce.py develop --output-dir "$run_dir"
python -B scripts/project3_final/reproduce.py infer   --output-dir "$run_dir"
python -B scripts/project3_final/reproduce.py score   --output-dir "$run_dir"
~~~

`develop` fits the camera and residual head, checks the paired strength comparison with two seeds and freezes the specified recipe. Add `--eval-blur` to that first command to compute out-of-fold application fidelity. `infer` seals RGB-only predictions before `score` reads test depth. Use a new output directory for each refit. The published configuration and weights in `frozen/` retain the exact identity recorded with the historical test evaluation.

## Experiments and source

| Experiment | Entry point or records |
|---|---|
| Original feature extraction, residual architecture, training objective and fit | [Feature extraction](scripts/extract_nyu_spatial_residual_independent.py) · [Head and training loop](scripts/run_nyu_spatial_residual_independent.py) |
| Historical selection, second-seed confirmation, freezing and locked scoring | [Development driver](scripts/spatial_residual_adjustment/run_development.py) · [Freeze driver](scripts/spatial_residual_adjustment/confirm_and_freeze.py) · [Historical evaluator](scripts/project3_final/evaluate.py) |
| Fresh-checkout development, inference and scoring | [Reproduction driver](scripts/project3_final/reproduce.py) · [Single-image inference](scripts/project3_final/infer_single.py) |
| Ten development ablations and second-seed controls | [CUDA replay](scripts/project3_final/replay_ablation.py) · [Fold and fit records](reports/nyu_ablation) |
| Field decomposition, stopping test and application fidelity | [Field audit](scripts/project3_final/audit_mechanistic_review.py) · [Development blur evaluation](scripts/project3_final/evaluate_dev_blur.py) |

To check the fold identities, selection, stopping test and blur statistics from the published records on CPU, run the following commands in the depth environment. The ablation checker also accepts `--official-split` with the prepared NYU split. The historical research drivers retain the original cache paths and source hashes. For a fresh refit, use the three-phase reproduction driver above.

~~~bash
python -B scripts/project3_final/audit_ablation.py
python -B scripts/project3_final/audit_mechanistic_review.py
python -B scripts/project3_final/evaluate_dev_blur.py --mode audit-csv
~~~
