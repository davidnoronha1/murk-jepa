# Target-weighted SAUVC depth pilot

Two copies of the 3.6M-parameter calibrated FLSea checkpoint were fine-tuned for 240 steps at a 448-pixel short side. Both used the same optimizer, frame order, horizontal flips, metric labels and checkpoint selection rule. The ordinary objective uses full-image log-depth and gradient losses. The target-weighted objective also averages a log-depth loss separately over the valid pixels of each visible gate or flare, then averages those per-instance losses. It needs no target mask at inference.

The training subset has 86 frames from 30 layouts. Validation has 29 frames from 10 other layouts and selects the checkpoint using the mean of gate and flare range MAE. Both selected checkpoints were at step 240. The 36 test renders cover 18 geometries across the ten published test layouts, each at visibility 80 m and 15 m with the same lighting. Development and test layouts are disjoint. The selected test views favor visible props. [SAUVC release](https://huggingface.co/datasets/jack-www/sauvc-v1)

## Metrics

Each model predicts raw axial depth. For target range, we take the median depth inside each visible instance mask and compare it with the median reference over the same valid pixels. The reference mask localizes the targets for scoring. We count absolute range errors of at least 0.5 m as large misses. The distance-bin CSV covers gates and flares separately.

| Target | Visibility | Ordinary MAE | Target-weighted MAE | Target-weighted median error | Target-weighted large misses |
|---|---:|---:|---:|---:|---:|
| Gate | 80 m | 0.261 m | **0.155 m** | 0.058 m | 1/15 |
| Gate | 15 m | 1.323 m | **0.459 m** | 0.196 m | 4/15 |
| Flare | 80 m | 0.621 m | **0.304 m** | 0.044 m | 2/13 |
| Flare | 15 m | 0.681 m | **0.303 m** | 0.075 m | 3/13 |

On gate pixels, target weighting scored 11.5% and 15.9% AbsRel at 80 m and 15 m visibility. Fixed 2 m scored 27.8% in both. Whole-frame error was 7.8–8.5% for target weighting and 6.1–7.1% for ordinary fine-tuning. At 15 m visibility the five gates in the 4–8 m distance bin still had 0.99 m mean range error with target weighting.

## Geometry and real pool

The RGB detector looks for the main gate's red and green uprights. The calibrated pinhole baseline uses horizontal separation and a nominal 1.5 m width to estimate axial range. A planar pose fit uses the upright segment endpoints and a 1.5 × 1.04 m rectangle. The simulated striped gate height was checked against training-layout metadata. The detector matched 8 of 15 visible gates at 80 m visibility and 0 of 15 at 15 m visibility. Both geometry methods scored 0.074 m mean axial error on the matches. All eight were around 2 m, where the fixed-distance baseline scored 0.020 m. The fitted plane normal was off by about 18–19 degrees despite the small range error, consistent with the detected color segments ending short of the true corners. [Gate dimensions in the SAUVC rulebook](https://sauvc.org/rulebook/)

The six held-out Narwhal frames give a visual check on real pool imagery. The fine-tuned models still show weak separation of the real gate, including on the near approach. The only gate ranges in the ROS bag come from the vehicle's own vision system. Quantitative real-pool validation requires independently measured ranges. The pool capture protocol is in `pool_measurement.md`. [Narwhal pool recording](https://huggingface.co/datasets/narwhal-auv/bawah-air)

## Reproduction

Run from the repository root. The workflow uses the same source data directory as the competition benchmark.

```bash
python3 scripts/download_sauvc_adaptation.py --root ../data/raw/competition_depth
PYTHONPATH=src .venv/bin/python scripts/train_depth_sauvc.py \
  --root ../data/raw/competition_depth --out runs/depth/sauvc_target_pilot \
  --initial runs/depth/train_flsea_mixed_calibration/front_calibrated.pt
PYTHONPATH=src .venv/bin/python scripts/eval_sauvc_targets.py \
  --root ../data/raw/competition_depth --out results/depth/sauvc_target_pilot \
  --student front=runs/depth/train_flsea_mixed_calibration/front_calibrated.pt \
  --student ordinary=runs/depth/sauvc_target_pilot/ordinary/best.pt \
  --student target_weighted=runs/depth/sauvc_target_pilot/target_weighted/best.pt
```
