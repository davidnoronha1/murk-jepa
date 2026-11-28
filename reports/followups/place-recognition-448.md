# 448 px place recognition

The existing 3M JEPA-style distillation encoder can already run on higher-resolution rectangles. Its generalized-mean pooling is independent of spatial resolution. A CPU shape check loaded the saved encoder and predicted-space checkpoints and returned unit-normalized 256- and 768-dimensional descriptors. The 160 checkpoint was trained for 10,000 steps at batch 256, seed 0, with a 224 px frozen DINOv2 teacher. Its selected checkpoint is at step 9500. The 448 training config is accepted as command-line overrides and generates paired 448 × 448 crops, while full-frame validation and evaluation retain the camera aspect ratio. For 1024 × 1360 originals the requested short side gives 154 × 210 at size 160 and 448 × 588 at size 448 after patch-grid rounding.

## Experiment order

1. Evaluate the existing 160 checkpoint at 448 first. This isolates the effect of increased input resolution at inference and requires no training. Benchmark both encoder descriptors and the existing predicted-space descriptor if time allows. Reuse the resized-frame cache under `results/murk_full448/cache`. Keep checkpoint choice fixed when changing resolution.
2. Train 448 JEPA-style distillation with the same 224 px teacher and existing 3M encoder. Start a dedicated, resumable run. The teacher sees the same crop as the student, resized back to 224, so the first experiment keeps the teacher resolution fixed. Train and validate on the existing split. Profile a short separate pilot for VRAM and step time before the full 10,000 steps. Batch 64 is a reasonable initial pilot value. A square 448 crop has 7.84 times the pixels of a 160 crop. If the full run requires a reduced batch, match the new batch and augmentation device in a new 160 control before attributing a difference to training resolution. Keep the original 160 model in the table as the historical reference.
3. Evaluate the new 448 checkpoint at both resolutions. The two-by-two train and eval comparison distinguishes the training effect from the effect at inference. Consider a 448 teacher in a separate ablation after the fixed-teacher comparison. Existing 224-to-448 pretrained resizing support is already in `Distillation.target`, though teacher compute and memory will rise.
4. Use chronological clean-database/murk-query evaluation on `qdch0ftq`. Report macro recall@1 and recall@5 over visit pairs for footprint IoU ≥ 0.1 at severity 0–8, keeping the pose-distance rows as a secondary measure. Compare against existing 448 DINOv2 and AnyLoc and the 160 student. Report per-pair variation and preselect architecture and checkpoint using `r23685bc` only. The existing validation selects the best encoder checkpoint using mean recall@1 at severities 0 and 5.
5. Profile the exact full evaluation shapes with the same GPU precision and batch sizes across checkpoints. Model forward costs are independent of image load, preprocessing, and database search, which can be timed separately. Report parameters, FLOPs, peak VRAM and latency alongside recall. The predictor head adds parameters and the predicted-space descriptor is three times larger. Treat it as a separate operating point if it improves retrieval.

## Existing entry points

Run from the repository root. The first command evaluates the existing 160 model on 448 input.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1
export HF_HOME="$PWD/../data/cache/hf"

.venv/bin/python scripts/feasibility.py --config configs/feasibility.yaml \
  --sites qdch0ftq --protocol pairwise --severities 0 1 2 3 4 5 6 7 8 \
  --batch 64 --num-workers 4 --device cuda --size 448 --frame full \
  --iou-thresholds 0.1 --pose-dists 5 --cache-dir results/murk_full448/cache \
  --extractor ckpt:runs/distill_jepa/best.pt --out results/murk_full448/distill_jepa_train160
```

The next command is the full train after the pilot. If the pilot measures a different viable batch, set that batch at initial launch and keep it fixed for resumption. Add `resume=true` on restart after `last.pt` exists. The trainer rejects config changes to batch, image resolution and augmentation device when resuming.

```bash
.venv/bin/python scripts/train.py --config configs/train_distill_jepa.yaml \
  out=runs/distill_jepa_448 cache_dir=.cache/murkjepa/train \
  size=448 frame=full teacher_size=224 batch=64 steps=10000 \
  num_workers=4 augment_device=torch eval_every=500
```

Use the same retrieval command with `ckpt:runs/distill_jepa_448/best.pt` and a distinct output directory. For the 160-resolution cells, change both `--size` and `--cache-dir` to the 160 values. The 448 cached RGB frames for 38,126 train and validation images require roughly 28 GiB plus metadata. The full 448 eval cache already exists. The original sweep script fixes evaluation at size 160 and uses old run names, so invoke the individual entry points above. The existing checkpoints and config were inspected and the paired training shape was tested. Full retrieval and training metrics remain to be measured.
