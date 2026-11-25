# Shared interfaces (contract between modules — do not change signatures without updating here)

Conventions: images are float32 torch tensors (C=3,H,W) or (B,3,H,W) in [0,1], RGB. Embeddings are (B,D) float, L2-normalised for retrieval. All randomness takes an explicit `torch.Generator` or int seed.

## murkjepa.degrade
- `presets.params_for_severity(severity: int, rng: np.random.Generator, held_out: bool=False) -> DegradeParams` (severity 0..8, 0-5 frozen bit-exact, 6-8 heavy/extreme; 0 = identity; held_out samples from a disjoint parameter range for extrapolation tests)
- `DegradeParams` dataclass: beta (3,) per-channel attenuation 1/m, backscatter B_inf (3,), particle_density, particle_size, forward_scatter_sigma, light_falloff, vignette, exposure, wb_gain (3,)
- `degrade(img: Tensor(3,H,W), params: DegradeParams, depth: Tensor(H,W)|None, seed: int) -> Tensor(3,H,W)` (depth in metres; None -> constant plane `default_depth=3.0`). Deterministic given seed. Severity-0 params return the input unchanged (allclose).
- `MurkAugment(severity_range=(0,5), held_out=False)`: callable `(img, depth=None, seed=None) -> img` for use in Datasets.

## murkjepa.models
- `encoders.SmallCNN(width: int=32, depth_blocks=(1,1,2,2), emb_dim: int=256)`: forward (B,3,H,W)->(B,emb_dim) via GeM pooling + linear; `.feature_map(x)` returns pre-pool map. Width presets giving ~1M/3M/5M/15M params: `encoders.build_encoder(size: str in {"1m","3m","5m","15m"}, emb_dim=256)`.
- `regularizers.vicreg(z, var_w=25, cov_w=1) -> Tensor`, `regularizers.sigreg(z, num_proj=256) -> Tensor` (Epps-Pulley/sketched isotropic Gaussian test), `regularizers.effective_rank(z) -> float`.
- `predictor.MLPPredictor(dim, hidden=1024)`, `predictor.GRUPredictor(dim, hidden=512)` forward (B,T,D)->(B,D), `predictor.ActionMLPPredictor(dim, action_dim)` forward (z,a).
- `jepa.JEPA(encoder, predictor, ema=0.996, reg="vicreg"|"sigreg"|"none", reg_weight=1.0)`: `.loss(ctx_imgs, tgt_imgs) -> (loss, logs: dict)`; `.loss_temporal(ctx_seq (B,T,3,H,W), tgt_img) -> (loss, logs)`; `.update_target()`; `.embed(x)` -> L2-normalised context-encoder embedding.
- `contrastive.InfoNCE(encoder, proj_dim=128, temperature=0.1)`: `.loss(view1, view2) -> (loss, logs)`; `.embed(x)`.

## murkjepa.eval
- `retrieval.build_index(db: np.ndarray (N,D)) -> faiss index` (inner product on L2-normalised).
- `retrieval.recall_at_k(query: (Q,D), db: (N,D), positives: list[set[int]], ks=(1,5,10)) -> dict[int,float]` (queries with no positives are excluded and counted in `n_valid`).
- `probes.collapse_stats(z) -> dict(std_mean, std_min, eff_rank)`.
- `compute.profile(model, input_shape=(1,3,128,128), device="cuda") -> dict(params, gflops, peak_vram_mb, latency_ms_bs1, latency_ms_bs32)`.

## murkjepa.data
- Dataset adapter protocol `PlaceDataset`: `__len__`, `image(i)->Tensor`, `pose(i)->np.ndarray (4,4)`, `survey_id(i)->str`, `site_id(i)->str`, `timestamp(i)->float`, `depth(i)->Tensor|None`.
- `synthetic.SyntheticPlaceDataset(n_sites, n_surveys, frames_per_survey, size=128, seed)`: procedurally generated seafloor-texture "sites" with revisits along noisy trajectories — used for tests/pipeline dev until real data arrives.
- `splits.split_by_survey(ds, val_surveys, test_surveys) -> dict[str, np.ndarray idx]` + `assert_no_leakage(...)`.
- `positives.pose_positives(ds, q_idx, db_idx, max_dist=5.0, max_yaw_deg=30.0) -> list[set[int]]` (indices into db_idx positions).
- `pairs.CrossConditionPairs(ds, idx, augment)` yields (ctx_img, tgt_img); `pairs.TemporalWindows(ds, idx, T=4, k=1, augment)` yields (ctx_seq, tgt_img).

## murkjepa.eval.extractors (evaluation backbones)
- `get_extractor(name, device, **kw)`: `"dinov2_cls"`, `"anyloc"`, or any timm model name. Returned object: `needs_fit`, `fit(batches)`, `__call__(x (B,3,H,W) in [0,1]) -> np.ndarray (B,D) L2-normalised`, `name`, `state_key()`.
- `eval.anyloc.AnyLoc(device, backbone="vit_giant_patch14_dinov2.lvd142m", layer=31, facet="value", n_clusters=32, size=None, pretrained=True)`: DINOv2 patch features (value facet of block `layer` via forward hook), hard-assignment VLAD with intra-normalisation; `fit` runs k-means on sampled patch descriptors; `save_vocab(path)` / `load_vocab(path)`.
