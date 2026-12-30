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

## Murk-Depth (monocular depth under murk) — `murkjepa.depth`

Units and frames: **depth = metres, planar Z along the LEFT camera's optical axis, in the ORIGINAL (unrectified, distorted) left image**, at `SealocDataset(frame="full", size=S)` resolution (default S=336 → H,W = 336,448). **Invalid = 0.** Images are RGB. Default cache root: `../data/cache/depth` (outside the repo).

Calibration convention (verified on all 17 visits: 0.3 px rectified |dy|, median stereo Z / DVL altitude ≈ 1.00): join `cameras.camera_sensor_id → camera_sensors.sensor_id → sensor_calibration_id → camera_calibrations`. Distortion vector in OpenCV order `(k1,k2,p1,p2,k3)`. Right sensor has `master_sensor_id` = left sensor. For `cv2.stereoRectify` use `R = sensor_rotation` (as given, NOT transposed) and `T = -R @ sensor_location` (shape (3,1)). Baseline = |sensor_location| ≈ 0.0705 m.

### depth.stereo
- `StereoCalib` (frozen dataclass): `K1, d1, K2, d2, R, T, size=(W,H), baseline`.
- `load_stereo_index(data_root) -> pd.DataFrame`: one row per LEFT frame (master) that has a registered pose: `image_label, right_label, visit (camera_group_label), site, left_path, right_path (absolute str or None), left_sensor_id, right_sensor_id, altitude, backscatter, timestamp`. Row order == `SealocDataset(data_root, visits=[visit], frame="full")` order for each visit.
- `calib_for(data_root, left_sensor_id, right_sensor_id) -> StereoCalib` (memoised).
- `SGBMParams` dataclass (defaults: block 5, num_disp 160, P1 8·b², P2 32·b², uniqueness 10, speckle_window 100, speckle_range 2, disp12_max_diff 1, lr_tol 1.0 px, clahe 2.0/8×8, z_range (0.3, 8.0), min_count 3).
- `stereo_depth(left_bgr, right_bgr, calib, out_hw, params=SGBMParams()) -> (depth float32 (H,W), stats dict(valid_frac, median_depth))`: rectify → CLAHE gray → SGBM_3WAY left + right matchers → left-right consistency → Z = f_rect·B/d → back-project valid rectified pixels, rotate into the original left camera (`R1.T @ X`), project with `K1,d1` (`cv2.projectPoints`), rescale to `out_hw`, per-output-pixel **median** Z over ≥ `min_count` points, else 0.

### depth.cache
- `build_visit_cache(data_root, visit, size=336, cache_root=DEFAULT, num_workers=8, stride=1) -> Path` → directory `<cache_root>/<visit>_s<size>/` (atomic: build in tmp dir, rename; skip if `done` exists) containing:
  - `images.npy` uint8 (N,3,H,W) — identical to `SealocDataset(frame="full", size).image(i)` × 255;
  - `stereo.npy` float16 (N,H,W);
  - `frames.csv` (`index, image_label, visit, site, timestamp, altitude, backscatter, valid_frac, stereo_median`);
  - `intrinsics.json` (`fx, fy, cx, cy` scaled to (H,W), `dist` (k1,k2,p1,p2,k3), `H, W`, `orig_W, orig_H`, `baseline`);
  - `done`.
  - Added later by `scripts/build_teacher_cache.py`: `teacher_disp.npy` float16 (raw relative inverse depth), `teacher_align.npy` float32 (N,2) = (s,t), `teacher_depth.npy` float16 metric-aligned teacher, `fused.npy` float16 (stereo where valid, else teacher_depth; always > 0).
- `DepthFrames(visit_dirs: list[Path])`: concatenated read-only memmap view; picklable (reopens memmaps in workers). `__len__`, `image(i) -> np.uint8 (3,H,W)`, `stereo(i) -> np.float32 (H,W)`, `fused(i) / teacher_depth(i) -> np.float32 (H,W) | None`, `frames` (concatenated DataFrame with `visit_dir` column), `intrinsics` (of the first dir), `hw`.

### depth.teacher
- `DepthAnythingTeacher(model_id="depth-anything/Depth-Anything-V2-Small-hf", input_short=518, device="cuda")` (Apache-2.0). `__call__(img (B,3,H,W) float [0,1] RGB) -> (B,H,W) float32` relative **inverse** depth (larger = nearer) at the input H,W. Internally: resize so short side = `input_short`, each dim rounded to a multiple of 14; ImageNet normalisation; bf16/fp16 autocast on CUDA; bilinear upsample back. `.model` is the `nn.Module`.
- `align_inverse_depth(disp, ref_depth, valid, iters=3) -> (s, t)` robust least squares fit `s·disp + t ≈ 1/ref_depth` on valid pixels (IRLS/trimmed). `to_metric(disp, s, t, min_depth=0.3, max_depth=10.) -> depth = 1 / clamp(s·disp+t, 1/max, 1/min)`. Torch and numpy inputs both accepted (single image (H,W) or batch (B,H,W) → s,t per image).

### depth.losses / depth.metrics
- `losses.silog(pred_log (B,1,H,W), target (B,1,H,W) metres, valid bool, lam=0.85)`; `losses.gradient_matching(pred_log, target, valid, scales=4)`; `losses.depth_loss(pred_log, target, valid, w_grad=0.5) -> (loss, logs dict)`.
- `metrics.depth_metrics(pred (H,W), gt (H,W), valid, align="none"|"median"|"affine_inv") -> dict(absrel, sqrel, rmse, log_rmse, d1, d2, d3, relief_rmse, relief_corr, relief_gt_rms, n)` per image (numpy or torch). `affine_inv` fits scale+shift in inverse depth (via `align_inverse_depth`) before scoring; `median` scales by median ratio.

### models.depth_net
- `DepthNet(encoder: SmallCNN, decoder_ch=64, init_depth=2.0)`: `forward(x (B,3,H,W) in [0,1], any H,W) -> log-depth (B,1,H,W)`. ImageNet normalisation inside. Taps the SmallCNN stem and each stage (/2, /2, /4, /8, /16), light U-Net/FPN decoder (depthwise-separable convs, bilinear upsampling), output bias initialised to `log(init_depth)`. `predict_depth(x) -> exp(forward(x))`.
- `build_depth_net(size in {"1m","3m","5m","15m"}, decoder_ch=None) -> DepthNet` (reuses `build_encoder` widths; total params reported in the docstring table).

### depth.dataset (training/validation data)
- `DepthTrainExamples(frames: DepthFrames, c: dict)`: map-style dataset indexed by `(epoch, i)` tuples (compatible with `murkjepa.train.train.StepBatches`). Returns `(student (3,s,s) float [0,1], clean (3,s,s) float, target (1,s,s) float32 metres, valid (1,s,s) bool)` where `s = c["crop"]` (default 256). Random crop from the cached (336,448) frame, horizontal/vertical flip and rot90 applied identically to image/target/valid. Target per `c["target"]` ∈ {`fused`, `stereo`, `teacher`}; valid = target>0 (stereo) / all-true for fused and teacher. Student: with prob `student_clean_prob` (0.2) clean, else severity uniform in `severity_range` ([0,8]) via `params_for_severity` + `degrade(img, params, depth=<fused crop, dense>, seed)`; all randomness from `np.random.default_rng((c["seed"], epoch, i))`.
- `murk_view(img (3,H,W) float, depth (H,W) float dense, severity, seed, held_out=False) -> (3,H,W)`: deterministic murk used by validation/eval (severity 0 = identity).

### train.depth_train
- `train_depth(c) -> Path(last.pt)`; config `configs/depth_base.yaml` (overrides `key=value`), entry `scripts/train_depth.py --config ... key=value ...`. Checkpoint dict: `config, step, model (DepthNet state_dict), optimizer, best, score_version, rng, cuda_rng, gpu_seconds, git_hash`. `best.pt` minimises `val_score` over validation severities (default 0,4,8).
- `load_depth_student(path, device="cpu") -> DepthNet` (eval mode) — rebuilds via `build_depth_net(c["model_size"], c["decoder_ch"])`.

### Depth evaluation (`scripts/depth_eval.py`)
- Inputs: `--cache-dirs` (test-site visit dirs), `--stride` (frame subsampling, default 10), `--severities 0..8`, `--held-out` (also run held-out params at severities 1..8), `--models` list of specs: `student:<name>=<ckpt>`, `teacher` (DA-V2 Small on the murky input), `plane` (constant depth = frame altitude), `teacher_clean` (teacher on the clean input; upper reference, severity-independent).
- Murky input = `murk_view(image, fused_depth, severity, seed=hash(frame_index, severity, held_out))` — identical across models. Ground truth = stereo (valid = stereo>0).
- Metrics per image via `depth_metrics` with align ∈ {`none`, `median`, `affine_inv`} (teacher only gets `affine_inv`/`median` since it is relative); averaged per (model, severity, held_out, align). Output: long-form `results.csv` + `per_image.csv` + `cost.csv` (params, GFLOPs, latency bs1 at 336×448 via `eval.compute.profile`).

After alignment, each image's prediction and stereo GT are independently detrended by a least-squares plane in pixel coordinates on the same valid pixels. `relief_rmse` measures RMS residual error in metres. `relief_corr` measures Pearson correlation between residuals and is zero when either has zero variance to numerical precision. `relief_gt_rms` gives the relief RMSE of a flat-plane prediction in metres. Empty masks yield NaN metrics.

Validation logs unaligned relief RMSE as `val_relief_s{sev}`. The checkpoint score `val_score` averages `(val_absrel_s{sev} + val_relief_s{sev} / 0.1) / 2` across severities, using 10 cm as the relief error scale. Resuming a legacy checkpoint starts best-score tracking at the first validation under the new formula.
