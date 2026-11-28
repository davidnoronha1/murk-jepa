# Murk-Depth validation on naturally varying backscatter

The existing held-out predictions already support a first test on real underwater images. Severity zero is the identity augmentation, so these rows used the collected gray-world-corrected RGB frames with their natural water conditions. The backscatter field provides a relative water-conditions proxy. Ground truth is SGBM stereo on valid pixels.

## Pilot results

All 886 sampled frames from the four held-out `qdch0ftq` visits join to a unique cached frame and have positive backscatter. The full held-out cache has 8,896 positive readings and 8,853 frames pass the 20% stereo-coverage criterion. Across all 17 visits, 43,709 of 47,022 frames have a recorded positive value. The 3,313 missing readings are all in the `r7jjskxq` training site.

| Held-out visit | Cached frames | Eval frames | Median cache backscatter | Base minus nomurk raw AbsRel, lowest within-visit quartile | Base minus nomurk raw AbsRel, highest within-visit quartile |
|---|---:|---:|---:|---:|---:|
| 2010-04-28 | 2,323 | 233 | 0.000213 | −0.0098 | −0.0112 |
| 2011-04-15 | 2,255 | 220 | 0.000179 | +0.0240 | +0.0202 |
| 2012-04-30 | 2,184 | 219 | 0.000167 | +0.0032 | +0.0125 |
| 2013-04-06 | 2,134 | 214 | 0.000521 | −0.0003 | −0.0027 |

Negative differences favor the augmentation-trained base student. The four visits show mixed results. A pooled top quartile would include 214 frames from 2013 out of 222 total, so it would largely compare different visits. Base raw AbsRel has Spearman correlation with backscatter between −0.014 and +0.059 within individual visits. This pilot gives little evidence of a consistent advantage as sensor backscatter increases in these images.

## Confirmatory pass

Use the existing held-out CSVs first. Pair the predictions by `(visit, image_label)` and compare base, nomurk, stereo-only, altitude plane and relative teacher on the same supported pairs. Require finite positive per-image backscatter and finite scores. For comparisons that include the plane, drop its three invalid-altitude frames from both sides of the pair. Define the main estimate as the within-visit high-versus-low change in paired `base − nomurk` error. Use raw AbsRel for that estimate and report matched affine-aligned AbsRel and relief correlation separately for the comparison with the teacher.

Report within-visit backscatter values as stored, quartile boundaries, ties, excluded frames, stereo coverage, altitude and reference relief. Check framewise stereo support by backscatter stratum with multiple coverage thresholds. Summarize results by visit and use contiguous timestamp blocks for a sensitivity interval. Four visits from one site support a descriptive result for those visits and provide little basis for a population-wide estimate.

Gray-world correction is part of the current image pipeline. Backscatter may vary with year, camera exposure, geometry, range, suspended particles and illumination. Review frames sampled across low and high within-visit strata before using visibility categories. Any raw-image test or independent depth reference should keep these results identifiable as the existing gray-world and SGBM benchmark.

## Reproduce the paired pilot

Run from `murk-jepa/`. This only reads the existing prediction and metadata files.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

paths = sorted(Path("../data/cache/depth").glob("qdch0ftq_*_s336/frames.csv"))
frames = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
outcomes = pd.read_csv(
    "results/depth/test_qdch0ftq/per_image.csv",
    usecols=["model", "severity", "held_out", "align", "visit", "image_label", "absrel"],
)
pair = outcomes[
    outcomes.severity.eq(0) & ~outcomes.held_out
    & outcomes["align"].eq("none") & outcomes.model.isin(["base", "nomurk"])
].pivot(index=["visit", "image_label"], columns="model", values="absrel")
pair = pair.reset_index().merge(frames, on=["visit", "image_label"], validate="one_to_one")
pair = pair[pair.backscatter.gt(0)].dropna(subset=["base", "nomurk"]).copy()
pair["quartile"] = pair.groupby("visit").backscatter.transform(
    lambda x: pd.qcut(x, 4, labels=False, duplicates="drop") + 1
)
pair["pooled_quartile"] = pd.qcut(pair.backscatter, 4, labels=False, duplicates="drop") + 1
pair["base_minus_nomurk"] = pair.base - pair.nomurk
print(pair.groupby(["visit", "quartile"]).base_minus_nomurk.agg(["size", "mean"]))
print(pd.crosstab(pair.visit, pair.pooled_quartile))
PY
```

To evaluate an additional checkpoint on the same real input protocol, run the evaluator with `--severities 0 --stride 10` and the four `qdch0ftq_*_s336` cache directories. The logged `image_label` and `visit` support the same metadata join.
