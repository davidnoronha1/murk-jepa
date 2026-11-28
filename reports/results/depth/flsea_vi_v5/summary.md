# Frozen Murk-Depth on forward-looking FLSea-VI

We evaluated the existing SEALOC-trained checkpoints on forward-looking underwater images without fine-tuning. The official subset contains 32 frames each from U Canyon and Sub Pier. The frames are the midpoints of 32 equal-count bins in timestamp order in each sequence. Original RGB and float32 reference depth are paired by timestamp at 608 × 968 pixels. FLSea reference depths are metric estimates reconstructed from multiple views. The official release is CC BY-NC-SA 4.0. [FLSea paper](https://doi.org/10.1002/rob.70291) · [FLSea-VI version 5](https://www.kaggle.com/datasets/viseaonlab/flsea-vi/versions/5)

The student input preserves aspect ratio at a 336-pixel short side. Predictions are scored on the native grid. We average errors per frame over finite positive reference pixels. Coverage gives the fraction of the image with a valid reference. The raw score evaluates distances in metres as predicted. The aligned score fits an affine transformation in inverse depth using the reference for each image. Depth Anything V2 Small produces relative inverse depth and has an aligned score. A fixed 2 m output is a simple raw metric baseline.

## Results

Mean absolute relative error (AbsRel) over all valid reference depths. Lower is better.

| Sequence | Frames | Mean coverage | Base raw | Clean-only raw | Fixed 2 m raw | Base aligned | Clean-only aligned | Teacher aligned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U Canyon | 32 | 86.4% | 0.714 | 0.656 | 0.408 | 0.245 | 0.236 | 0.082 |
| Sub Pier | 32 | 71.8% | 0.867 | 0.799 | 0.423 | 0.258 | 0.277 | 0.078 |

The base student had higher raw error than a fixed 2 m prediction on both sequences. In Sub Pier its median prediction per frame stayed between 3.13 and 3.70 m, while reference frame medians spanned 1.16–2.87 m. The teacher also had lower error on both sequences after the same per-image fit, showing that the difference includes scene geometry as well as absolute scale. The change from SEALOC to FLSea brings a different camera angle, scene, camera and lighting, so this test does not isolate the effect of orientation alone.

The separate 15-frame pipeline check used the example pairs published by SPADE at revision `fd24ed650668993c1766daf9b56c7bc6ff1faf9d`. Its mean valid coverage was 76.1%. Base, clean-only and fixed 2 m raw AbsRel were 0.563, 0.532 and 0.382. With matching affine alignment, base, clean-only and teacher AbsRel were 0.219, 0.224 and 0.062. These frames are reported separately from the official subset. [SPADE example pairs](https://github.com/Jayzhang2333/Sparsity-Adaptive-Depth-Estimator/tree/fd24ed650668993c1766daf9b56c7bc6ff1faf9d/example_data)

## Reproduce the official subset

Run from the repository root. The first command fetches the two sequence subsets and records file hashes. The second writes the report tables and comparison panel. Set the Hugging Face cache path to the local Depth Anything V2 Small weights.

```bash
.venv/bin/python scripts/download_flsea_subset.py \
  --out ../data/raw/flsea/vi_v5 --per-sequence 32

MPLCONFIGDIR=/tmp/murkjepa-flsea-mpl HF_HOME="$PWD/../data/cache/hf" \
HF_HUB_OFFLINE=1 PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/python scripts/depth_eval_flsea.py \
  --root ../data/raw/flsea/vi_v5 --manifest ../data/raw/flsea/vi_v5/pairs.txt \
  --student base=runs/depth/train_base/best.pt \
  --student nomurk=runs/depth/train_nomurk/best.pt \
  --teacher --device cpu --scene-path-parts 2 --out results/depth/flsea_vi_v5
```
