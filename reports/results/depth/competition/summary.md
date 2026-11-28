# Murk-Depth on underwater competition scenes

The original SEALOC and calibrated front-facing checkpoints were evaluated without changing their weights. SAUVC is a quantitative synthetic test. The other three panels illustrate model output on limited footage and have no independent metric scene-depth reference.

## Synthetic SAUVC

We selected front-camera images from all ten published test layouts. Within each layout we selected the available views with the largest visible gate and flare masks, using separate views when available. The subset covers 18 unique geometries, each in two renders with the same lighting and depth and different haze. Gates appeared in 15 views and flares in eight at each haze setting. The selection emphasizes visible targets and does not estimate performance over the full test split.

We used the release's axial depth in metres on the native grid. Scores exclude unresolved depth and values outside 0.1–12 m. Target scores use directly visible instance masks, with frame-mean absolute relative error averaged over supported views. The renders and axial-depth data matched the published SHA-256 manifest. [SAUVC dataset card](https://huggingface.co/datasets/jack-www/sauvc-v1)

| Region | Haze | Original AbsRel | Front-facing AbsRel | Fixed 2 m AbsRel |
|---|---|---:|---:|---:|
| Whole frame | 0 | 0.830 | 0.381 | 0.572 |
| Whole frame | 2 | 1.000 | 0.368 | 0.572 |
| Gate | 0 | 0.506 | 0.309 | 0.278 |
| Gate | 2 | 0.749 | 0.353 | 0.278 |
| Flare | 0 | 3.353 | 1.608 | 2.440 |
| Flare | 2 | 4.430 | 2.254 | 2.440 |

The adapted model improves whole-frame AbsRel and beats fixed 2 m at both haze levels. On the gate masks, fixed 2 m still has lower error. Flares have high relative errors even in the clearer renders.

## Qualitative checks

- **Narwhal pool bag**. Six JPEG frames sampled uniformly across the interval with gate distance telemetry. The near pool floor is visible in the estimated depth, while the thin gate bars blend into the background in the front-facing prediction. The bag download matched the LFS SHA-256. The team's own gate estimates were used only to find the time window. [Narwhal recordings](https://huggingface.co/datasets/narwhal-auv/bawah-air)
- **DFKI docking**. Four frames from DFKI's public under-ice ROV clip. This is an external camera view of the vehicle docking. The front-facing model produces a near-flat map with little separation between the station and background. Zenodo returned HTTP 403 for the dataset archive. [DFKI dataset](https://zenodo.org/records/13928144) · [DFKI DeepLeng video page](https://robotik.dfki-bremen.de/en/research/robot-systems/deepleng)
- **SandPipe**. Four RGB frames from the MIMIR authors' GIF. The public preview has text overlays and no matching depth maps. The front-facing predictions show little pipe detail. Zenodo returned HTTP 403 for the RGB and depth archive, leaving metric evaluation pending. [MIMIR release](https://zenodo.org/records/10406384) · [SandPipe preview](https://github.com/remaro-network/MIMIR-UW/blob/main/media/MIMIR-sandpipe.gif)

## Reproduction

The two scripts are in `scripts/`. Place the release's `annotations.json` and `manifest.json` in `../data/raw/competition_depth/` as `sauvc_annotations.json` and `sauvc_manifest.json`. Run `python3 scripts/download_sauvc_depth_subset.py --root ../data/raw/competition_depth`.

For the visual checks, save the Narwhal bag `rosbag2_2026_05_04-11_19_45_0.db3` as `narwhal_11_19_45.db3`, DFKI's `2022_EurEx-LUNa_Docking-ROV.mp4` as `dfki_docking_rov.mp4`, and the authors' `MIMIR-sandpipe.gif` in the same directory. Then run from the repository root.

```bash
PYTHONPATH=src .venv/bin/python scripts/depth_eval_competition.py \
   --root ../data/raw/competition_depth --out results/depth/competition \
   --base runs/depth/train_base/best.pt \
   --front runs/depth/train_flsea_mixed_calibration/front_calibrated.pt
```
