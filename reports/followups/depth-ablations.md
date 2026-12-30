# Murk-Depth ablations

Use the existing 3.60M base checkpoint as the control. It was selected at step 13,000 from a 20,000-step run using the validation site `r23685bc`. Keep that validation site and the original training sites fixed. Run the same severity and water-range conditions on `qdch0ftq` for final comparisons. Compare raw student depth and matched affine-aligned shape, including relief correlation. Use the same frames and stereo masks for paired analyses.

## Resolution pilot completed

I ran the base checkpoint on CPU in FP32 at four input resolutions with antialiased RGB downsampling and depth predictions resized to native 336×448 stereo coordinates. The sample was 20 valid held-out frames, five from each visit, with the existing severity and seed logic at severities 0, 4 and 8. These are exploratory results. Ratios in the final column are input pixel counts relative to 336×448.

| H×W | Raw AbsRel s0 / s4 / s8 | Affine AbsRel s8 | Affine relief correlation s8 | Pixel count |
|---|---:|---:|---:|---:|
| 192×256 | 0.0870 / 0.0895 / 0.1032 | 0.0426 | 0.2365 | 33% |
| 240×320 | 0.0908 / 0.0930 / 0.0820 | 0.0420 | 0.3006 | 51% |
| 288×384 | 0.1020 / 0.0993 / 0.0671 | 0.0412 | 0.3684 | 73% |
| 336×448 | 0.0756 / 0.0993 / 0.0597 | 0.0407 | 0.3955 | 100% |

At severity 8, the pilot shows a larger penalty for lower resolution in raw depth and relief than in aligned AbsRel. Report the full sweep on the complete matched-frame protocol and measure latency and GFLOPs directly. An inference-only sweep isolates resize effects and avoids rebuilding the caches.

The current evaluator sets the model input with module constant `HW` and returns predictions to the reference resolution. This read-only Python wrapper changes the in-process model input dimensions while keeping the native cache and evaluator code intact. Start with validation for decisions, use test for final reporting, and use the held-out cache glob with `--stride 500 --severities 0 4 8` to reproduce the four-visit quick coverage.

```bash
# run from the repository root
export PYTHONPATH=src
export HF_HOME=../data/cache/hf
export HF_HUB_OFFLINE=1
cache=../data/cache/depth
for size in 192x256 240x320 288x384 336x448; do
  .venv/bin/python -c '
import sys
sys.path.insert(0, "scripts")
import depth_eval
depth_eval.HW = tuple(map(int, sys.argv.pop(1).split("x")))
depth_eval.main()
' "$size" --cache-dirs "$cache"/r23685bc_*_s336 \
      --models student:base=runs/depth/train_base/best.pt \
      --stride 10 --held-out --out "results/depth/ablate_resolution_val/$size"
done
```

For a checked-in implementation, expose explicit student input size and record it in `config.json` with the cost input shape. Keep murk generation before resizing and teacher preprocessing fixed for a teacher comparison. Profile each shape and model on the same GPU with controlled benchmark order, repeated measurements and batch-1 medians. If low-resolution training is worth testing after inference profiling, change crop and validation input size explicitly or build matching new caches. The current training `size` setting selects on-disk caches and cannot resize existing ones.

## Model capacity

Model selection and training config already support model presets `5m` and `15m`. CPU instantiation confirmed these are **6,136,522** and **18,100,522** total depth model parameters with their default decoder widths, versus **3,599,416** for the base. Existing model documentation gives 8.348 and 24.226 GFLOPs at 336×448 versus 4.946 for base. Measure deployment timing alongside accuracy. These presets vary both encoder and decoder width. Use `decoder_ch=48` in a separate controlled comparison if isolating encoder width matters.

The configuration loader and existing cache discovery were verified for 10 training and three validation visits. Use the same seed, 20,000 optimizer updates, batch 64, data split, augmentation and optimizer schedule as the existing control. Train the 5m preset first. Run the 15m preset sequentially if the capacity comparison is still useful. A short GPU dry run in a separate output directory can check memory. The cosine schedule depends on `steps`, so a short run extended with `resume=true` starts from the short schedule and cannot serve as the full-budget comparison.

```bash
.venv/bin/python scripts/train_depth.py --config configs/depth_base.yaml \
  num_workers=6 model_size=5m out=runs/depth/ablate_width_5m
# Follow with model_size=15m out=runs/depth/ablate_width_15m.
.venv/bin/python scripts/depth_eval.py --cache-dirs "$cache"/qdch0ftq_*_s336 \
  --models plane teacher student:base=runs/depth/train_base/best.pt \
      student:width5m=runs/depth/ablate_width_5m/best.pt \
  --stride 10 --held-out --out results/depth/ablate_width_test
```

The resolution and capacity comparisons should report clean and severity-8 errors, held-out severity-8 raw error, scene-relief metrics and measured cost. Use validation to choose finalists and report all planned test comparisons. The current base config's 0.2 forced-clean probability yields about 28.9% identity samples because the remaining draws include severity zero with probability 1/9.

## JEPA-style dense feature distillation

The training dataset returns the clean crop as well as the corrupted crop, with shared geometry. `train_depth` currently discards the clean tensor and supervises the student with cached fused metric targets. The cache contains depth maps and affine fits. A latent feature term needs a new path.

1. Add an optional training-only feature head that projects the bottleneck tensor into a frozen teacher feature space. Return bottleneck features only on the training path. Keep the depth architecture, metric supervision and deployed inference forward consistent with base.
2. Reuse the Depth Anything V2 Small backbone and preprocessing on the paired clean crop. The installed model exposes `model.backbone(pixel_values=... ).feature_maps` and the depth model itself uses those features. Check feature dimensions at runtime. Drop the CLS token for token sequences and reshape by the patch grid before aligning normalized spatial features. Use `torch.no_grad()` and FP32 normalized loss to keep the frozen targets detached and safe for backward. A 224×224 teacher crop yields a 16×16 patch grid for 14-pixel patches, matching a 256×256 student crop with a /16 bottleneck spatial grid after aligned resizing.
3. Compare `depth_loss + λ × mean(1 − cosine_similarity)` with a matched λ=0 control. Start with λ values 0.1 and 0.3 on validation and log the two terms separately. Preserve base settings outside the auxiliary term. Test the checkpoint-loading path with old and new checkpoints, include the feature head in training resume state, and omit it from deployment cost.
4. Smoke-test finite losses, gradients to the student and projection, frozen teacher parameters, geometric alignment, and the λ=0 depth path. Benchmark training wall time before a full run. Cached full-frame latent maps would change crop context for the teacher and should be treated as a separate protocol.

Inference cost is identical to the base architecture for a correctly removed training-only head. An improvement should hold across validation severities and on the held-out comparisons, with clean raw accuracy and unseen-murk raw error reported alongside shape gains.
