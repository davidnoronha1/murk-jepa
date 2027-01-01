# murk-jepa

Small, compute-efficient vision models for underwater robots in murky water: visual place recognition and monocular depth, trained with physically based synthetic turbidity and evaluated against frozen foundation models.

The project asks two questions on real seafloor imagery from [SEALOC](https://sealoc.github.io/sealoc/) (CC BY 4.0):

1. **Place recognition.** Can a ~3M-parameter encoder trained with a cross-condition JEPA objective ("predict the embedding of the same frame under different water") recognise revisited places under murk, compared with a compute-matched contrastive baseline and with frozen DINOv2 / AnyLoc?
2. **Depth (Murk-Depth).** Can a 3.6M-parameter monocular depth network, supervised by stereo and distilled from Depth Anything V2, stay accurate as water gets murkier?

The answers are reported honestly below, including where the small models lose.

**[Try the depth model in your browser →](https://murk-jepa.neswk.workers.dev)** Pick a held-out seafloor frame or upload your own, turn up the murk, and compare the student trained with murk against the same network trained on clear water. Both models run locally with ONNX Runtime Web, and nothing is uploaded.

![Murk sweep on a held-out frame: input, student trained with murk, student trained without murk, stereo reference](docs/media/murk_sweep.gif)

*One held-out frame as murk rises from clear (0) to extreme (8) and back. Columns: murky input, student trained with murk, the same network trained without murk, stereo reference. Colour is depth: red is near, blue is far (the range is printed on the stereo tile). AbsRel (defined below) is against stereo; lower is better. [MP4](https://murk-jepa.neswk.workers.dev/media/murk_sweep.mp4)*

## What is in here

- **Physically motivated murk renderer** (`src/murkjepa/degrade/`). Depth-dependent per-channel attenuation, backscatter, Gaussian forward scatter, marine-snow particles, artificial light fall-off, vignetting, exposure and white-balance errors. Nine severity levels (0 = clean, 6–8 = extreme), a held-out parameter range for extrapolation tests, a deterministic reference implementation and a batched GPU/torch version for training-time augmentation.
- **SEALOC tooling** (`src/murkjepa/data/`). Loader with pose, survey and footprint metadata, footprint-IoU and pose-distance positives, chronological visit-pair splits with leakage checks, and a uint8 memmap image cache.
- **Self-supervised training** (`src/murkjepa/models/`, `src/murkjepa/train/`). Cross-condition JEPA with an EMA target and VICReg or SIGReg regularisation, temporal JEPA (GRU over consecutive frames), InfoNCE, a pose-supervised triplet upper bound, and distillation from a frozen clean-view DINOv2 teacher (JEPA-style and contrastive variants). All methods share the same encoder sizes (1M–15M), step budget and data stream.
- **Evaluation** (`src/murkjepa/eval/`). FAISS retrieval with recall@k over chronological visit pairs, a reimplementation of AnyLoc (DINOv2 ViT-G value-facet features + VLAD), collapse statistics (effective rank) and a compute profiler (params, GFLOPs, VRAM, latency).
- **Murk-Depth** (`src/murkjepa/depth/`, `src/murkjepa/models/depth_net.py`). SGBM stereo reference depth with left-right checks reprojected into the original distorted left image, a Depth Anything V2 Small teacher aligned to metric scale, a lightweight U-Net/FPN `DepthNet` on the same small CNN encoder, SILog + gradient-matching losses, and metrics including plane-removed "relief" error. Follow-up scripts fine-tune and evaluate on forward-looking [FLSea-VI](https://www.kaggle.com/datasets/viseaonlab/flsea-vi/versions/5) and the synthetic [SAUVC](https://huggingface.co/datasets/jack-www/sauvc-v1) competition scenes.

Module contracts (shapes, units, conventions) are documented in [`INTERFACES.md`](INTERFACES.md).

## Results

All numbers below are copied from the tracked summaries in [`reports/`](reports/); see those files for per-pair tables, configs and caveats.

**Reading the numbers.** Murk severity runs from 0 (clear water) to 8. Severities 6–8 are "extreme" and are shaded grey in every plot.

| Metric | Meaning | Better |
|---|---|---|
| Recall@1 (%) | share of murky query images whose nearest database image is a true revisit of the same place | higher |
| Retained at sev. 8 | Recall@1 at severity 8 divided by Recall@1 on clear water: how much of its clean accuracy a method keeps | higher |
| AbsRel | mean of \|predicted − true depth\| / true depth over valid stereo pixels, so 0.05 means 5 % off on average | lower |
| δ < 1.25 | share of pixels whose prediction is within a factor of 1.25 of the true depth | higher |
| Relief RMSE (mm) | error after removing the best-fit seafloor plane from both prediction and stereo, so it scores only the bumps (coral, rocks) and not the overall distance | lower |
| Relief correlation | correlation between predicted and true plane-removed relief; 0 means the bumps aren't captured at all (a flat plane always scores 0) | higher |

### Place recognition under murk

Held-out SEALOC site `qdch0ftq`, clean database, murky queries, macro recall@1 (%) over chronological visit pairs at footprint IoU ≥ 0.1 (higher is better). Source: [`reports/results/report/summary.md`](reports/results/report/summary.md).

| Method | Params (M) | Sev. 0 | Sev. 4 | Sev. 8 | Retained at sev. 8 |
|---|---:|---:|---:|---:|---:|
| AnyLoc ViT-G VLAD @448 | 1136 | 21.87 | 18.91 | 5.62 | 25.7% |
| DINOv2 ViT-B CLS @448 | 86 | 15.49 | 11.69 | 1.24 | 8.0% |
| DINOv2 ViT-B CLS @160 | 86 | 11.27 | 7.38 | 0.66 | 5.8% |
| JEPA + VICReg (self-sup.) | 3 | 1.77 | 1.20 | 0.88 | 49.5% |
| InfoNCE (self-sup.) | 3 | 1.54 | 1.45 | 1.37 | 88.9% |
| Temporal JEPA (self-sup.) | 3 | 1.65 | 0.50 | 0.49 | 29.6% |
| Distilled from DINOv2, JEPA-style | 3 | 4.01 | 3.43 | 1.84 | 45.8% |
| Distilled from DINOv2, contrastive | 3 | 4.90 | 4.35 | 1.02 | 20.8% |

![Recall@1 versus murk severity for all methods](reports/results/report/murk_all_methods.png)

*Recall@1 (higher is better) as only the query images get murkier; the database stays clear. "Held-out site 1" in the title is `qdch0ftq`. Orange and blue are the frozen foundation models (AnyLoc, and DINOv2 at two input resolutions, dashed = 160 px). Solid green and purple are the 3M students distilled from DINOv2. The pale dotted and dashed lines near the bottom are the 3M self-supervised encoders. The grey band marks the extreme severities 6–8. The big models start far higher but fall steeply. The small ones start low and stay flat, which is why their "retained" column looks good.*

Takeaways: on this benchmark, self-supervised 3M encoders trained from scratch are far below frozen foundation models in absolute recall, and cross-condition JEPA did not beat compute-matched InfoNCE. Distillation from a clean-view DINOv2 teacher roughly triples the small model's clean recall. A 448 px follow-up plan is in [`reports/followups/place-recognition-448.md`](reports/followups/place-recognition-448.md).

### Murk-Depth on held-out SEALOC frames

886 frames from the four held-out `qdch0ftq` visits, stereo ground truth, raw (unaligned) AbsRel, lower is better. "Raw" means the predicted metric depth is scored as-is, with no per-image rescaling to match stereo. Source: [`reports/results/depth/test_qdch0ftq/results.csv`](reports/results/depth/test_qdch0ftq/results.csv).

| Model | Sev. 0 | Sev. 4 | Sev. 8 |
|---|---:|---:|---:|
| Student trained with murk (3.6M) | 0.081 | 0.094 | 0.059 |
| Student trained without murk | 0.077 | 0.173 | 0.175 |
| Altitude plane baseline (uses DVL altitude) | 0.075 | 0.075 | 0.075 |

Training with the murk augmentation keeps the student stable as water degrades, while the no-murk ablation more than doubles its error. On these mostly flat, downward-looking scenes a plane at the measured altitude is a strong baseline. With per-image affine alignment the teacher (Depth Anything V2 Small, 24.8M params) still leads (AbsRel 0.033 vs 0.042 at severity 0). The student runs at about 4.9 GFLOPs versus 53.6 for the teacher ([`cost.csv`](reports/results/depth/test_qdch0ftq/cost.csv)).

The murk-trained student's error at severity 8 is lower than on clear water. The same dip shows in the severity plots in [`reports/results/depth/test_qdch0ftq/`](reports/results/depth/test_qdch0ftq/), which explains every depth plot.

![Murk-Depth demo panel on a held-out frame](reports/results/depth/demo_qdch0ftq/panel.png)

*One held-out frame: clean image, the severity-6 input the models see, stereo reference, teacher and student. The colour bar is depth in metres. **In this panel blue is near and red is far**, the opposite of the renders below. "Oracle affine" means the teacher's relative depth was rescaled per image to best fit stereo, a help the student does not get. AbsRel: lower is better.*

#### Examples

Held-out frames from four survey years at murk severity 6, rendered by [`scripts/build_demo_assets.py`](scripts/build_demo_assets.py). Colours run from red (near) to blue (far) over each row's stereo range plus a margin (printed on the stereo tile). Dark purple means the prediction lies beyond that range. Black in the stereo column means no valid stereo match. The AbsRel under each student is for that frame; lower is better. In these rows the no-murk ablation reads murky water as distant seafloor.

![Four held-out frames: clean, murky input, both students and stereo](docs/media/examples.jpg)

The murk renderer at each severity, on the same frame:

![The same frame rendered at murk severities 0 to 8](docs/media/severity_strip.jpg)

90 consecutive frames from the 2010 survey, with murk ramping up over the clip. Here the reference and AbsRel use fused depth (stereo where valid, filled with the aligned teacher elsewhere), not stereo alone ([MP4](https://murk-jepa.neswk.workers.dev/media/survey_clip.mp4)):

![Survey clip with rising murk and both students' depth](docs/media/survey_clip.gif)

Forward-looking transfer (FLSea fine-tune and a single global scale calibration) and the SAUVC competition-scene checks are written up in [`reports/results/depth/flsea_mixed/summary.md`](reports/results/depth/flsea_mixed/summary.md) and [`reports/results/depth/competition/summary.md`](reports/results/depth/competition/summary.md). The [live demo](https://murk-jepa.neswk.workers.dev) has a 3D point cloud. An offline point-cloud viewer of the student and stereo clouds is in [`reports/results/depth/demo_qdch0ftq/index.html`](reports/results/depth/demo_qdch0ftq/index.html); GitHub only shows its source, so download it and open it in a browser.

### Online demo

[![Screenshot of the browser demo](docs/media/demo_site.jpg)](https://murk-jepa.neswk.workers.dev)

The [demo](https://murk-jepa.neswk.workers.dev) is the static site in [`site/`](site/), served by Cloudflare Workers ([`wrangler.jsonc`](wrangler.jsonc)). It contains:

- both 3.6M-parameter students exported to ONNX by [`scripts/export_onnx.py`](scripts/export_onnx.py), with ImageNet normalisation and `exp()` inside the graph. They run on WebGPU when available, otherwise WASM, at about 0.4 s per model per frame with single-threaded WASM on a desktop CPU;
- a JavaScript port of the murk renderer ([`site/murk.js`](site/murk.js)). Its water physics matches the Python reference to within 2×10⁻⁷. The marine snow uses its own random generator;
- 13 held-out SEALOC frames with stereo and fused depth (uint16, millimetres) for live AbsRel, a severity sweep chart and a 3D point cloud.

To rebuild and deploy it:

```bash
PYTHONPATH=src .venv/bin/python scripts/export_onnx.py runs/depth/train_base/best.pt site/models/murk-trained.onnx
PYTHONPATH=src .venv/bin/python scripts/export_onnx.py runs/depth/train_nomurk/best.pt site/models/no-murk.onnx
PYTHONPATH=src .venv/bin/python scripts/build_demo_assets.py extract --cache-root ../data/cache/depth --out demo_bundle.npz
PYTHONPATH=src .venv/bin/python scripts/build_demo_assets.py build demo_bundle.npz
python -m http.server -d site 8000   # local preview
bunx wrangler deploy
```

## Tech stack

Python 3.10–3.12, PyTorch, ONNX / ONNX Runtime Web, three.js, Cloudflare Workers (demo hosting), timm (DINOv2), Hugging Face Transformers (Depth Anything V2), FAISS, OpenCV (SGBM stereo), scikit-learn, fvcore, pandas, matplotlib, TensorBoard, pytest.

## Project structure

```
configs/              YAML configs for feasibility eval, training methods and depth runs
scripts/              entry points: download, feasibility eval, train, depth cache/train/eval, plots, sweeps
src/murkjepa/
  data/               SEALOC loader, synthetic dataset, splits, positives, pair samplers, image cache
  degrade/            murk renderer (reference + batched GPU), severity presets
  models/             SmallCNN encoders, JEPA, InfoNCE, predictors, regularisers, DepthNet
  train/              training loop, augmentation, distillation, depth training
  eval/               retrieval, AnyLoc, extractors, probes, compute profiling
  depth/              stereo depth, caches, teacher, losses, metrics, point clouds
tests/                pytest suite (runs on CPU with synthetic data and small fixtures)
reports/              tracked result summaries, plots and follow-up write-ups
site/                 browser demo (ONNX models, JS murk renderer, sample frames, videos)
docs/media/           README renders and GIFs
INTERFACES.md         module contracts
```

## Setup

```bash
python -m venv .venv
# torch 2.11 is known to work; newer builds without torch.jit.script break fvcore
.venv/bin/pip install -e . "torch==2.11.0" "torchvision==0.26.0" timm faiss-cpu opencv-python-headless \
    scikit-learn fvcore pandas matplotlib pyyaml pytest transformers tensorboard

# Tests (CPU, no dataset needed)
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Data lives outside the repository, by default in `../data/` (see `configs/feasibility.yaml` and `configs/depth_base.yaml`). Datasets, checkpoints and full run outputs are not tracked; only small summaries under `reports/` are.

```bash
# Download SEALOC sites (parallel connections)
scripts/download_sealoc.sh ../data/raw/sealoc qdch0ftq

# Frozen-backbone feasibility evaluation on the held-out site
PYTHONPATH=src .venv/bin/python scripts/feasibility.py --config configs/feasibility.yaml --sites qdch0ftq

# Train one method (jepa, contrastive, temporal, triplet, distill_jepa, distill_contrastive)
PYTHONPATH=src .venv/bin/python scripts/train.py --config configs/train_jepa.yaml

# CPU smoke run without real data
PYTHONPATH=src .venv/bin/python scripts/train.py --config configs/train_jepa.yaml \
    source=synthetic device=cpu encoder_size=tiny
```

Depth pipeline commands (stereo cache, teacher cache, training, evaluation) and every training option are documented in [`INTERFACES.md`](INTERFACES.md) and the per-experiment summaries under `reports/`. Full training used a single CUDA GPU.

## Data and licences

- SEALOC: CC BY 4.0. FLSea-VI and SAUVC are downloaded from their public releases by the scripts in `scripts/`; check their own terms.
- Depth Anything V2 Small (Apache-2.0) and DINOv2 weights are fetched from Hugging Face / timm at runtime.
- Code and the exported model weights are MIT-licensed ([`LICENSE`](LICENSE)). The sample frames under `site/samples/` and the renders under `docs/media/` are derived from SEALOC (CC BY 4.0).
- ONNX Runtime Web and three.js (both MIT) are loaded from jsDelivr by the demo page. Full attributions are in [`CREDITS.md`](CREDITS.md).
