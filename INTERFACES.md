# Shared interfaces (contract between modules — do not change signatures without updating here)

Conventions: images are float32 torch tensors (C=3,H,W) or (B,3,H,W) in [0,1], RGB. Embeddings are (B,D) float, L2-normalised for retrieval. All randomness takes an explicit `torch.Generator` or int seed.

## murkjepa.degrade
- `presets.params_for_severity(severity: int, rng: np.random.Generator, held_out: bool=False) -> DegradeParams` (severity 0..8, 0-5 frozen bit-exact, 6-8 heavy/extreme; 0 = identity; held_out samples from a disjoint parameter range for extrapolation tests)
- `DegradeParams` dataclass: beta (3,) per-channel attenuation 1/m, backscatter B_inf (3,), particle_density, particle_size, forward_scatter_sigma, light_falloff, vignette, exposure, wb_gain (3,)
- `degrade(img: Tensor(3,H,W), params: DegradeParams, depth: Tensor(H,W)|None, seed: int) -> Tensor(3,H,W)` (depth in metres; None -> constant plane `default_depth=3.0`). Deterministic given seed. Severity-0 params return the input unchanged (allclose).
- `gpu.degrade_batch(images, severities, depth, generator, held_out=False)` accepts floating BCHW RGB, integer severities of shape `(B,)` in 0–8, depth in metres of shape `(B,H,W)` or `None` for 3 m, and a generator on the image device. The result has the input shape, dtype and device. Severity zero preserves each input pixel. The renderer samples the preset distributions with torch and combines anisotropic particle footprints by their maximum opacity.
- `MurkAugment(severity_range=(0,5), held_out=False)`: callable `(img, depth=None, seed=None) -> img` for use in Datasets.

## murkjepa.models
- `encoders.SmallCNN(width: int=32, depth_blocks=(1,1,2,2), emb_dim: int=256)`: forward (B,3,H,W)->(B,emb_dim) via GeM pooling + linear; `.feature_map(x)` returns pre-pool map. Width presets giving ~1M/3M/5M/15M params: `encoders.build_encoder(size: str in {"1m","3m","5m","15m"}, emb_dim=256)`.
- `regularizers.vicreg(z, var_w=25, cov_w=1) -> Tensor`, `regularizers.sigreg(z, num_proj=256) -> Tensor` (Epps-Pulley/sketched isotropic Gaussian test), `regularizers.effective_rank(z) -> float`.
- `predictor.MLPPredictor(dim, hidden=1024)`, `predictor.GRUPredictor(dim, hidden=512)` forward (B,T,D)->(B,D), `predictor.ActionMLPPredictor(dim, action_dim)` forward (z,a).
- `jepa.JEPA(encoder, predictor, ema=0.996, reg="vicreg"|"sigreg"|"none", reg_weight=None, pred_loss="cosine", pred_weight=None)`: `.loss(ctx_imgs, tgt_imgs) -> (loss, logs: dict)`; `.loss_temporal(ctx_seq (B,T,3,H,W), tgt_img) -> (loss, logs)`; `.update_target()`; `.embed(x)` -> L2-normalised context-encoder embedding.
- `contrastive.InfoNCE(encoder, proj_dim=128, temperature=0.1)`: `.loss(view1, view2) -> (loss, logs)`; `.embed(x)`.

## murkjepa.eval
- `retrieval.build_index(db: np.ndarray (N,D)) -> faiss index` (inner product on L2-normalised).
- `retrieval.recall_at_k(query: (Q,D), db: (N,D), positives: list[set[int]], ks=(1,5,10)) -> dict[int,float]` (queries with no positives are excluded and counted in `n_valid`).
- `probes.collapse_stats(z) -> dict(std_mean, std_min, eff_rank)`.
- `compute.profile(model, input_shape=(1,3,128,128), device="cuda") -> dict(params, gflops, peak_vram_mb, latency_ms_bs1, latency_ms_bs32)`.

## murkjepa.data
- `sealoc.SealocDataset(..., size=224, frame="crop")` returns a square centre crop by default. With `frame="full"`, it scales the short side to `size` and rounds each scaled dimension to the nearest positive multiple of 14 (ties to even patch counts). A 1360×1024 source at size 448 yields a `(3,448,588)` tensor including both edges.
- `image_cache.build_image_cache(ds, indices, size, cache_dir, num_workers)` returns a read-only uint8 memmap of shape `(N,3,H,W)`. Frames within one map must have the same output dimensions. The key includes the frame mode, height and width.
- Dataset adapter protocol `PlaceDataset`: `__len__`, `image(i)->Tensor`, `pose(i)->np.ndarray (4,4)`, `survey_id(i)->str`, `site_id(i)->str`, `timestamp(i)->float`, `depth(i)->Tensor|None`.
- `synthetic.SyntheticPlaceDataset(n_sites, n_surveys, frames_per_survey, size=128, seed)`: procedurally generated seafloor-texture "sites" with revisits along noisy trajectories — used for tests/pipeline dev until real data arrives.
- `splits.split_by_survey(ds, val_surveys, test_surveys) -> dict[str, np.ndarray idx]` + `assert_no_leakage(...)`.
- `positives.pose_positives(ds, q_idx, db_idx, max_dist=5.0, max_yaw_deg=30.0) -> list[set[int]]` (indices into db_idx positions).
- `pairs.CrossConditionPairs(ds, idx, augment)` yields (ctx_img, tgt_img); `pairs.TemporalWindows(ds, idx, T=4, k=1, augment)` yields (ctx_seq, tgt_img).

## murkjepa.eval.extractors (evaluation backbones)
- `TimmGlobal` supports rectangular inputs for timm Vision Transformers using dynamic positional embeddings. AnyLoc derives its rectangular patch grid from the input tensor.
- `get_extractor(name, device, **kw)`: `"dinov2_cls"`, `"anyloc"`, or any timm model name. Returned object: `needs_fit`, `fit(batches)`, `__call__(x (B,3,H,W) in [0,1]) -> np.ndarray (B,D) L2-normalised`, `name`, `state_key()`.
- `eval.anyloc.AnyLoc(device, backbone="vit_giant_patch14_dinov2.lvd142m", layer=31, facet="value", n_clusters=32, size=None, pretrained=True)`: DINOv2 patch features (value facet of block `layer` via forward hook), hard-assignment VLAD with intra-normalisation; `fit` runs k-means on sampled patch descriptors; `save_vocab(path)` / `load_vocab(path)`.

## Feasibility evaluation

`scripts/feasibility.py` accepts the following CLI options and YAML keys.

| CLI | YAML key | Default | Effect |
| --- | --- | --- | --- |
| `--frame {crop,full}` | `frame` | `crop` | Selects SEALOC preprocessing. Synthetic images stay square. |
| `--iou-thresholds 0.1 0.3` | `iou_thresholds` | `[0.1]` | Reports `footprint_iou_<t>` for positive-area intersections with IoU ≥ t, for t in [0, 1]. |
| `--pose-dists 2 5` | `pose_dists` | `[5.0]` | Reports `pose_<d>m` for planar distances ≤ d metres within a site. |

All thresholds share the extracted features and candidate geometry for each visit comparison. Defaults produce `footprint_iou_0.1` and `pose_5m`.

## train

Run `PYTHONPATH=src .venv/bin/python scripts/train.py --config configs/train_jepa.yaml` from the repository root. Replace `jepa` with `contrastive`, `temporal`, or `triplet` for the other runs. Each method YAML overlays `configs/train_base.yaml`. Trailing `key=value` arguments override individual YAML values. The Python entry points are `murkjepa.train.train.load_config(path, overrides=())` and `train(config) -> Path`, which returns the last checkpoint path.

- **Sites and images.** SEALOC training uses qdchdmy1, r29mrd5h and r7jjskxq. Validation uses r23685bc. The dataset selectors exclude the held-out qdch0ftq. The per-visit uint8 caches in `cache_dir` use `size=160 frame=full`. With the default `augment_device=cpu`, workers resize training crops to square views and independently sample rotation, flip and severity 0–8 using the run seed, epoch, example and view. Validation keeps the configured frame geometry. Use `source=synthetic device=cpu encoder_size=tiny` for a CPU smoke run.
- **Device augmentation.** Set `augment_device=cuda` with CUDA training, or `augment_device=torch` to use the same batched implementation on the configured training device (including CPU). Workers lazily map each visit read-only and collate selected uint8 slices. CUDA transfers use pinned batches. The training process samples independent crop areas, quarter turns, flips and water conditions per view from a generator keyed by run seed and optimizer step. Bilinear grid sampling produces square crops. Distillation shares the exact crop with its clean teacher. Training validation resets its water generator on every evaluation and uses the frame altitude where available. Validation loaders use at most two workers and release them after each pass. Standalone evaluation uses the reference renderer.
- `train.gpu_augment.gpu_augment(images, size, severity_range, generator, *, sizes=None, clean_prob=None)` accepts BCHW uint8 or unit-range float frames and returns a square float BCHW batch. Optional `sizes` holds the unpadded height and width per frame. Supplying `clean_prob` returns a `(student, clean_teacher)` pair.
- **Methods.** JEPA predicts a second condition of the same frame with an MLP and EMA teacher. InfoNCE uses the same shuffled frames and views. Temporal JEPA uses a GRU over `T` consecutive frames and predicts the frame `k` positions after the last context frame. Both JEPA objectives support `reg=vicreg|sigreg|none`. **Triplet is a pose-supervised upper bound.** By default a positive comes from another visit to the same site within 2 planar metres. The hardest of four sampled same-site candidates at least 10 metres away supplies the negative.
- **JEPA loss.** The target is detached. The default `cosine` term averages `2 - 2*cos(prediction, target)` over the batch with weight 25. `mse` sums squared errors across the raw embedding coordinates and averages across examples. `smooth_l1_legacy` applies mean smooth L1 to unit-length vectors. Both alternatives default to prediction weight 1. Set `pred_weight` or `reg_weight` to override. Regularizers use raw context embeddings, pooling all context frames into one batch for temporal training. VICReg defaults to weight 1 with internal variance and covariance coefficients 25 and 1. SIGReg defaults to 1,000. On a CPU initialization with seed 17, 64 Gaussian input pairs, an 8-dimensional linear encoder and a width-16 MLP predictor, weighted cosine was 46.85, VICReg was 9.55 and raw SIGReg was 0.04834 (48.34 weighted).
- **Loss and timing columns.** `pred_loss` and `reg_loss` are weighted contributions whose sum is `loss`. The corresponding `pred_loss_raw` and `reg_loss_raw` precede weighting. `pred_reg_ratio` divides the weighted terms and is blank for a zero denominator. All methods report `wall_seconds_per_step` and `data_wait_seconds_per_step`, averaged over steps since the previous log or resume. Wall time includes elapsed validation and checkpoint overhead between log points. Data wait measures blocking on the training loader, including iterator startup on the first interval.
- **Budget.** Defaults are a 3m encoder, 256-dimensional embedding, batch 64, and 10,000 AdamW updates with 500 warmup steps and cosine decay. CUDA training uses bfloat16 AMP. Epochs shuffle deterministically and drop the partial final minibatch. `samples_seen` counts anchor examples (one temporal window counts once). `gpu_seconds` accumulates CUDA-event time for the training updates including EMA, excluding loading, logging and validation. The CPU value is zero.
- **Metrics and checkpoints.** Each method writes TensorBoard events and `metrics.csv` under `runs/train_<method>/`. Validation at `eval_every` and the final step averages R@1/5 over valid chronological visit pairs at footprint IoU 0.1. Database images are clean, and queries use severities 0 and 5. Three successive evaluations with clean validation effective rank below 2 emit a warning. `best.pt` maximises the mean of clean and severity-5 R@1. `last.pt` records the latest evaluation. Both contain the context encoder, full objective, optimizer, counters, RNG state, config and Git revision.
- **Resume and extraction.** Append `resume=true` to continue from `out/last.pt`. For JEPA checkpoints predating the cosine default, set `pred_loss=smooth_l1_legacy pred_weight=1` and the original numeric `reg_weight` to resume the same objective. Keep the original step budget to reproduce the original schedule, or set a larger total with `steps=<total>` to extend it. Evaluation accepts `get_extractor("ckpt:<path>", device)` and feasibility accepts `--extractor ckpt:<path>`. The extractor uses fp16 autocast and returns float32 unit-length descriptors. Its state key is the checkpoint file's SHA-256 digest.

### Frozen-teacher distillation

Both distillation configs use the base student, optimizer, step budget and validation protocol. From the repository root, launch either run with the pretrained teacher weights available in the local timm/Hugging Face cache.

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python scripts/train.py --config configs/train_distill_jepa.yaml
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python scripts/train.py --config configs/train_distill_contrastive.yaml
```

- Each pair shares the existing square training crop, rotation and flip. The student bypasses water augmentation with probability `student_clean_prob=0.2`. Otherwise it draws from the inclusive `severity_range=[0,8]`, where zero also yields a clean view.
- The teacher always sees the clean crop, resized with its short side at `teacher_size=224` and each dimension rounded to the nearest positive multiple of 14. ImageNet normalization and timm pooling match the global extractor. The default `teacher=vit_base_patch14_dinov2.lvd142m` yields a 768-dimensional unit CLS descriptor. The teacher stays frozen in evaluation mode and uses bfloat16 autocast on CUDA. Set `teacher_pretrained=false` for random initialization.
- `distill_jepa` maps the raw student embedding through a GELU MLP with `predictor_hidden=1024`. Its loss averages `2 - 2*cos(prediction, target)` with `pred_weight=1`. Set `reg_weight` above its default of zero to apply VICReg to the raw student embedding. Validation also reports `val_pred_clean_r1` and `val_pred_murk_r1`. Best-checkpoint selection uses the standard student-space score.
- `distill_contrastive` uses a linear projection and averages student-to-teacher and teacher-to-student cross-entropy on the batch cosine similarities. The temperature starts at `temperature=0.07` and stays fixed unless `learnable_temperature=true`.
- `teacher_params` counts frozen teacher parameters. Cumulative `teacher_gpu_seconds` measures clean-target preprocessing and forward time within `gpu_seconds`. Both timing counters resume from the checkpoint and are zero on CPU.
- For either distillation checkpoint, `ckpt:<path>` returns the normalized student descriptor (256 dimensions by default). `ckpt_pred:<path>` applies the saved prediction head and returns the normalized teacher-space descriptor. The two extractors have distinct feature-cache keys.
