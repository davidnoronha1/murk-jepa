# Mixed FLSea and SEALOC fine-tuning

We adapted the existing 3.6M-parameter Murk-Depth base checkpoint with 360 optimizer steps. The batch stream alternates original SEALOC training sites and FLSea examples. SEALOC retains its original fused supervision, square crops and simulated murk. FLSea uses the full forward-facing image with preserved aspect ratio, optional horizontal flips, and loss only on valid metric depth. Its log-depth loss puts more weight on absolute scale than the original SEALOC loss does. The model and its single-image inference path are unchanged.

The FLSea training subset contains 128 frames each from Flatiron and Coral Table Loop. Horse Canyon provides 32 validation frames. U Canyon and Sub Pier are held out, with the same 32 frames per sequence as the original transfer evaluation. We split by complete sequence. Some FLSea sequences share collection regions and dates. Checkpoint selection averages the FLSea validation AbsRel and the mean raw SEALOC validation AbsRel across severities 0, 4 and 8. [FLSea-VI release](https://www.kaggle.com/datasets/viseaonlab/flsea-vi/versions/5)

## Held-out results

The selected mixed checkpoint was step 360. Fine-tuning reduced shape error on both FLSea sequences under the same per-image affine fit used for the original checkpoint. Raw error still exceeded the fixed 2 m baseline on both sequences. We then fitted a single global multiplier of 0.580 on the 256 training images. It reduced Horse Canyon raw AbsRel from 0.636 to 0.370 using the same preprocessing as the FLSea test evaluator. It is baked into the model's output bias and needs no reference or scale fitting at inference.

| FLSea sequence | Original raw | Mixed raw | Calibrated front raw | Fixed 2 m raw | Original affine | Mixed affine | Teacher affine |
|---|---:|---:|---:|---:|---:|---:|---:|
| U Canyon (32 frames) | 0.714 | 0.654 | **0.333** | 0.408 | 0.245 | 0.195 | 0.082 |
| Sub Pier (32 frames) | 0.867 | 0.469 | **0.316** | 0.423 | 0.258 | 0.215 | 0.078 |

Affine scores are unchanged by a global scale multiplier. The calibrated model beats the fixed baseline on both sequences, but substantial distance error remains. These two sequences only establish transfer within this FLSea sample.

On 886 held-out SEALOC frames, both fine-tuned checkpoints had higher raw error than the original at every tested severity.

| SEALOC checkpoint | Severity 0 | Severity 4 | Severity 8 |
|---|---:|---:|---:|
| Original | 0.081 | 0.094 | 0.059 |
| Mixed | 0.246 | 0.211 | 0.145 |
| Calibrated front | 0.562 | 0.541 | 0.499 |

Use the original checkpoint for downward-facing imagery and the calibrated checkpoint for forward-facing FLSea-like imagery.

## Reproduction

Run these commands from the repository root.

```bash
.venv/bin/python scripts/download_flsea_subset.py \
  --sequence canyons/flatiron --sequence red_sea/coral_table_loop \
  --per-sequence 128 --out ../data/raw/flsea/vi_v5_train
.venv/bin/python scripts/download_flsea_subset.py \
  --sequence canyons/horse_canyon --per-sequence 32 --out ../data/raw/flsea/vi_v5_val
PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  .venv/bin/python scripts/train_depth.py --config configs/depth_flsea_mixed.yaml
PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  .venv/bin/python scripts/calibrate_flsea_depth.py \
  --checkpoint runs/depth/train_flsea_mixed/best.pt --out runs/depth/train_flsea_mixed_calibration
PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  .venv/bin/python scripts/depth_eval_flsea.py \
  --root ../data/raw/flsea/vi_v5 --manifest ../data/raw/flsea/vi_v5/pairs.txt \
  --scene-path-parts 2 --device cuda \
  --student front_calibrated=runs/depth/train_flsea_mixed_calibration/front_calibrated.pt \
  --out results/depth/flsea_front_calibrated
PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  .venv/bin/python scripts/depth_eval.py \
  --cache-dirs ../data/cache/depth/qdch0ftq_*_s336 --severities 0 4 8 --stride 10 \
  --models student:front_calibrated=runs/depth/train_flsea_mixed_calibration/front_calibrated.pt \
  --out results/depth/test_qdch0ftq_flsea_front_calibrated
```
