# Monocular metric depth and video consistency

This is the reproduction code for AIAA 3201 Project 3. We chose efficient deployment (E) as our Part 3 improvement. UniDepthV2 ViT-S predicts metric depth from RGB. D0 keeps the baseline's 490 × 644 internal resolution, uses TensorRT FP16 and returns the depth-weighted background blur directly from the GPU. All model weights are frozen. The course inputs and outputs are 480 × 640 for NYU.

| Course task | Implementation | Result in the report |
|---|---|---|
| 5.1 · Classical stereo and framewise video | [StereoSGBM and Depth Anything V2 Small](scripts/part1) | 15 Middlebury scenes, 2.500 px mean disparity error, 78.046% coverage |
| 5.2 · Single-image metric depth and video consistency | [UniDepth inference, NYU evaluation, Video Depth Anything and comparison rendering](scripts/part2) | Unmodified RGB-only UniDepth scored 0.11453 AbsRel, 0.39883 m RMSE and 89.23% δ₁. The two relative-depth models processed the same 70 frames at 24 FPS. |
| 5.3 · Efficient deployment and application | [Engine export, rendering, timing and figure reproduction](scripts/part3) | D0 scored 0.11433 AbsRel, 0.39869 m RMSE and 89.23% δ₁. The full D0 GPU blur took 7.96 ms median and 8.62 ms P95 on an RTX 4060 Ti. |
| Supplement to Table 5 | [A/B/C/D/F methods](scripts/explorations) | Method-specific comparisons accompany the formal E result. |
| Historical calibration study M | [Source, frozen head, fold records and reproduction commands](historical/M) | Across 795 scene-held-out development images, AbsRel was 0.10414 for strict B, 0.09869 for focal scaling and 0.09019 for M. |

![Depth inference and blur rendering time by pipeline](examples/application_stages.png)

## Inputs and environments

Run the commands from the repository root. All modules use Python 3.10. Git is required for the three pinned upstream checkouts. The preparation commands use the exact revisions, asset URLs, file sizes and SHA-256 digests recorded under [environment](environment). Set up the sources before installing the requirements.

~~~bash
python -m scripts.shared.prepare sources
python -m scripts.shared.prepare stereo
python -m scripts.shared.prepare video
python -m scripts.shared.prepare nyu
python -m scripts.shared.prepare unidepth
~~~

The stereo command merges both archives under `data/raw/middlebury/MiddEval3/trainingQ`. For a manual download, place [MiddEval3-data-Q.zip](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip) and [MiddEval3-GT0-Q.zip](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip) in `data/raw/middlebury/`, then run `python -m scripts.shared.prepare stereo` to check and extract them. The stereo `--verify-only` check covers both archives and their extracted training files.

The NYU group contains the labelled HDF5 file and official splits.mat. The video group installs the two Small checkpoints inside their upstream checkouts. The UniDepth group installs the versioned configuration and safetensors weights. Each group accepts --verify-only to check an existing installation.

**Parts 1 and 2 video.** Use the Windows CUDA environment for matching the published video outputs.

~~~powershell
py -3.10 -m venv .venv-video
.\.venv-video\Scripts\python -m pip install -r environment/step2-windows-pip.txt
.\.venv-video\Scripts\Activate.ps1
~~~

**NYU and TensorRT.** Use Linux x86-64 or WSL2 with an NVIDIA GPU and CUDA-compatible driver. The reference system had an 8 GiB RTX 4060 Ti, PyTorch 2.5.1+cu121 and TensorRT 10.13.3.9. Rebuild a plan on the target GPU. The exporter checks ONNX Runtime FP32 against the fixed-grid PyTorch graph, then checks the TensorRT output against the same reference.

~~~bash
python3.10 -m venv .venv-depth
source .venv-depth/bin/activate
python -m pip install -r environment/unidepth-linux-pip.txt
python -m pip install -r environment/deployment.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
~~~

## 5.1 and 5.2 baselines

~~~bash
python -m scripts.part1.stereo --output runs/stereo
~~~

Stereo saves signed floating-point disparity in pixels, its valid mask, metric depth, a disparity visualization and per-scene statistics. The scene macro average weights each scene equally. A disparity is valid when finite, nonnegative and positive after adding doffs. MAE uses the intersection with finite positive ground truth. Coverage uses all valid ground truth in the region as its denominator.

Run all three video commands in order in the Windows video environment. The comparison renderer uses the imageio-ffmpeg package from that environment.

~~~powershell
.\.venv-video\Scripts\python -m scripts.part1.framewise
.\.venv-video\Scripts\python -m scripts.part2.video
.\.venv-video\Scripts\python -m scripts.part2.compare
~~~

The resulting outputs/video/davis_rollercoaster/comparison folder contains the labelled RGB / framewise / video MP4 and its rendering metadata. Both models use the same decoded RGB frames. Each has one fixed inferno range for the whole clip. The optional --clip Tokyo-Walk_rgb uses the first 100 frames. For the NYU commands below, activate the Linux .venv-depth environment.

~~~bash
python -m scripts.part2.metric --image examples/input.png --output runs/native
python -m scripts.part2.metric --split test --output runs/native-test
python -m scripts.part2.score --split test --predictions runs/native-test --per-image runs/native-scores.csv
~~~

The predictor reads only RGB. The scorer crops rows 45–470 and columns 41–600 (zero-based), masks GT strictly inside 0.001–10 m, clips predictions to that range, and averages the three metrics per image. Ground truth is used only by the scorer. File names are six-digit zero-based NYU IDs. The test set had been used in earlier project studies. The final E rendering study reused sealed scores and accessed development RGB for timing and image checks.

## 5.3 · Build, render and measure E

~~~bash
python -m scripts.part3.build --mode d0 --output runs/d0
python -m scripts.part3.render examples/input.png runs/blur.png --plan runs/d0/default.plan --depth runs/depth.npy
python -m scripts.part2.metric --split test --plan runs/d0/default.plan --output runs/d0-test
python -m scripts.part2.score --split test --predictions runs/d0-test --per-image runs/d0-scores.csv
~~~

To score the submitted depths directly, extract depth_results.zip and pass its part3/official/D0.npy as --predictions. It contains 654 float32 maps in the official split order. Rebuilt plans may select different FP16 kernels. The compiled plan identity and the exporter’s numerical checks are recorded in build.json.

The baseline application uses a Gaussian with σ = 8 px, radius 24, reflected boundaries and a smooth transition from 2 to 2.5 m. D0 runs the identical operation on the inference stream. The timing starts with in-memory uint8 RGB and ends with the complete uint8 RGB image on the host. Image decoding, writing and optional metric depth readback sit outside this interval.

~~~bash
python -m scripts.part3.benchmark --arm N0_SciPy --output runs/native-cpu.json
python -m scripts.part3.benchmark --arm D0_SciPy --plan runs/d0/default.plan --output runs/d0-scipy.json
python -m scripts.part3.benchmark --arm D0_OpenCV --plan runs/d0/default.plan --output runs/d0-opencv.json
python -m scripts.part3.benchmark --arm D0_GPU --plan runs/d0/default.plan --output runs/d0-gpu.json
python -m scripts.part3.build --mode c0 --output runs/c0
python -m scripts.part3.benchmark --arm C0_GPU --plan runs/c0/default.plan --output runs/c0-gpu.json
python -m scripts.part3.fidelity --plan runs/d0/default.plan --output runs/fidelity.json
python -m scripts.part3.aggregate --output runs/paper-figure
~~~

Each benchmark command measures one pipeline in its own process on the same 24 development RGB images. It reports serial throughput, P50, P95, a separate stage breakdown and device-wide peak memory alongside the increment over an empty CUDA context. C0 uses the smaller 434 × 574 grid. The aggregate command uses the archived rotated and isolated measurements, checks their worker receipts, regenerates Figure 7 and verifies every entry in the published summary. It runs on CPU with NumPy and Matplotlib.

### Matched native-grid deployment

Section 7 reports a separate four-arm experiment on the same 24 development scenes. It uses the depth-only PyTorch forward (N0-single) and the frozen D0 plan. Both pack the same host RGB, upload it once and return the finished host RGB. In two balanced four-round sessions, deployment at fixed GPU blur reduced P50 from **24.18 to 7.81 ms** (3.09 times as fast, paired 95% interval 3.05–3.11). Serial throughput was 41.2 and 126.4 FPS. The sampled warm device peaks were 1802.5 and 1388.5 MiB, or 678 and 264 MiB over the empty context. With SciPy held fixed, P50 was 46.54 and 29.62 ms. Figure 7 retains its original five-configuration sessions.

On all 604 development images, each backend reproduced its own frozen metric depth. Against SciPy at the same depth, the maximum GPU render difference was one 8-bit level for both paths. No new test scoring was performed. [Protocol](scripts/part3/matched_protocol.json) · [Individual timings and fidelity checks](evidence/matched_records.json) · [Statistics by session](evidence/matched_summary.json)

Replay on CPU from the repository or from the Canvas ZIP. The optional LaTeX output reproduces the four rows in Section 7.

~~~bash
python -m scripts.part3.matched_results --check evidence/matched_summary.json --latex runs/matched-table.tex
python -m scripts.part3.matched_results --records depth_results.zip
~~~

To collect new measurements, use the Linux CUDA environment and the D0 plan built on your GPU. The registered worker checks for other GPU processes. Repeated runs on a new TensorRT build may produce different output digests. The CPU replay reports those matches separately from the comparison to SciPy at identical depth.

~~~bash
python -m scripts.part3.matched_benchmark --plan runs/d0/default.plan --output runs/matched
python -m scripts.part3.matched_results --records runs/matched/records.json --output runs/matched-summary.json
~~~

### Tables 2 and 3

Recompute the depth latency and the historical ablations on CPU with Python and NumPy. This command uses only the small files included in this repository.

~~~bash
python -m scripts.part3.depth_results
~~~

For Table 2, [the original rotated timing CSV](evidence/depth_rotated.csv) contains 120 host-RGB-to-host-depth calls per arm, covering five rounds and 24 development scenes. At the same 490 × 644 grid, single-output PyTorch and TensorRT reached 23.07 and 6.97 ms median, respectively (P95 25.79 and 7.31 ms). The full application in Figure 7 ends after rendering and RGB readback. The three starred NYU test scores in Table 2 come from native N0 on 654 images. The [parity record](evidence/n0_single_check.json) covers a separate set of 604 development images on which N0-single and N0 returned identical depth.

To take new GPU measurements, prepare the NYU data, the pinned UniDepth checkpoint and the Linux environment above. Build the D0 and C0 plans on the target GPU. The first command compares native and single-output depth on the registered 604 images. The second rotates N0, N0-single, L0, D0 and C0 with eight warmups per block. It times a synchronized call from in-memory RGB to one independent float32 depth map on the host, then computes the output digest outside the timed interval. Each command writes a CSV and a JSON summary.

~~~bash
python -m scripts.part3.depth_benchmark parity --output runs/depth-parity
python -m scripts.part3.depth_benchmark time --d0-plan runs/d0/default.plan --c0-plan runs/c0/default.plan --output runs/depth-timing
~~~

Table 3 uses [records from the earlier low-grid study](evidence/low_grid_ablations.zip). The CPU command reads the 654 per-image scores, the 24-image timing panel and each arm's independent memory measurement. In those records, `fp16` denotes H0, `int8` denotes the encoder-only INT8 arm, and `legacy` denotes the texture gate. The prefix-reuse and discard-and-rerun paths share the recorded routed depth scores and have separate measured timings and memory. These files reproduce the table statistics. The public engine builder supports the D0 and C0 FP16 configurations used for fresh measurements.

## Team explorations

The optional methods take predictions from the appropriate baseline. A and D operate on the framewise DA-V2 video. B uses the unmodified metric prediction and the single global scale 0.9428609556 frozen on the development split. C refines local metric depth using RGB guidance. F uses depth to control the amount of background blur. For pixel-level comparison to the team's A/C/D/F replay use OpenCV 4.10.

~~~bash
python -m scripts.explorations.run A --output runs/A.npz
python -m scripts.explorations.run D --output runs/D.npz
python -m scripts.explorations.run B --depth runs/native/input.npy --output runs/B.npy
python -m scripts.explorations.run C --image examples/input.png --depth runs/native/input.npy --output runs/C.npy
python -m scripts.explorations.run F --image examples/input.png --depth runs/native/input.npy --output runs/F.png
~~~

## Recomputing the reported comparisons

To reproduce Figure 4 and both panels of Table 4 on CPU, put the companion Canvas file `depth_results.zip` in the repository root and run the command below. The only extra Python packages are NumPy and Matplotlib. The reference rendering used Python 3.10, NumPy 1.24.0 and Matplotlib 3.7.5.

~~~bash
python -m scripts.part3.figure4_table4 --results depth_results.zip --output runs/figure4-table4
~~~

`--results` also accepts the extracted archive directory. Choose a new output directory. It will contain `figure4.pdf` and `table4.md`. Open `START_HERE.html` in the extracted results for links to the individual records. The paths below are relative to the archive root.

| Report | Records and computation |
|---|---|
| Figure 4 | Under `part3/application/`, panels (a) and (b) use the archived measurements in `official_reuse.json` and `depth_stats.json`. Panel (a) combines an earlier 24-image test timing panel with accuracy on 654 images. N0 and D0 in panel (b) use measured total increments. Panel (c) uses 120 development timings per build plus its memory reading and original `center_build.json` receipt under `builds/{1,2,3}/`. The command checks the three plan identities, the shared ONNX digest and every plotted value against `figure4_data.json`. The plan hash in `freeze.json` identifies build 1 as the engine used in the reported application. A fresh export writes its own `build.json`. |
| Table 4 | Under `part3/application/scipy/`, `blur_timing.csv` supplies the rotated and isolated end-to-end timings. The separate CPU renderer P50 values come from the original session records in `sessions/`. Those records retain session medians for this column. The command averages the per-image values in `blur_quality.csv` and recomputes the 95% intervals by resampling all images of each selected scene, with the original seed and 2,000 draws over 185 scenes. |
| Figure 7 | Run python -m scripts.part3.aggregate on CPU with the public evidence. The D0 + SciPy uninstrumented medians in the two rotated sessions were 37.66 and 29.28 ms. Pooling the calls gives 36.21 ms. The stacked bars use means from separately instrumented calls. |
| Table 5, A and D | Average DAV2, A and D separately over the 69 rows of explorations/video_pairs.csv. Compute the percentage decrease from DAV2. Fusion and scoring share Farnebäck flow and forward–backward matching. The clip has no reference depth. |
| Table 5, B and M | In Canvas, explorations/B_scale.json records B's frozen multiplier. The M row uses the 795-image development folds. The package also preserves M's later evaluation on the previously inspected 654-image test split. Run `python historical/M/scores.py` here to check both sets of paired means and the frozen head. [M training and evaluation](historical/M) |
| Table 5, C | For the grayscale filter, average the F1 and texture false-edge columns in explorations/C_test_edges.csv. For the separate learned variant, group explorations/C_learned/per_image.csv by method (raw and new_C). For its full depth time, take the median ms in per_call.csv for raw and retreat in complete mode on the same 27 development images. This includes the auxiliary depth model and refinement. |
| Table 5, F | explorations/F_run.json identifies the half-fallback variant. Average changed_fraction in explorations/F_test.csv over 654 images. A pixel counts if any RGB channel changes against ordinary blur at the same depth. Both F renderers use a linear 2–3 m transition and σ = 6 px. |

The public evidence directory includes the A/C/D/F summary and the measured E runs. The companion archive supplies the per-image and per-pair diagnostics, playable videos and the complete D0 metric depth stack. M's original training and scoring code, clean-checkout reproduction driver and frozen residual weights are public. The original C evaluator is archived in the team's research workspace. [M study](historical/M) · [Representative outputs](examples) · [Public evidence](evidence)
