# Murk-Depth test plots: held-out site `qdch0ftq`

These plots cover 886 frames from the four held-out `qdch0ftq` survey visits (2010–2013), scored against stereo depth. The numbers are in [`results.csv`](results.csv) and the compute costs in [`cost.csv`](cost.csv). The settings of the run are in [`config.json`](config.json).

## Models

| Name in the plots | What it is |
|---|---|
| `base` | the 3.6M student trained **with** the murk augmentation, on fused targets (stereo, with the aligned teacher filling the gaps). This is the model called "trained with murk" in the main README and demo. |
| `nomurk` | the same network trained on clear water only ("trained without murk") |
| `stereo_only` | the same network trained with murk, but on stereo targets only, with no teacher fill-in |
| `teacher` | Depth Anything V2 Small (24.8M), run on the murky image |
| `teacher_clean` | the same teacher run on the **clean** image at every severity: a reference for how well the teacher could do if the water were clear, so its line is flat |
| `plane` | a flat seafloor at the altitude measured by the vehicle's DVL. It uses no image, so it is flat too. |

## How to read every severity plot

- **x-axis:** murk severity, from 0 (clear) to 8. The **grey band** marks the extreme severities 6–8.
- **Solid lines with circles:** the murk settings used in training ("in-range").
- **Dashed lines with squares:** the **held-out murk parameters**, a murk range never seen in training. This tests extrapolation. These lines start at severity 1, because severity 0 is clear water either way.
- **Left panel, "per-image affine fit":** each prediction's inverse depth is rescaled and shifted per image to best fit stereo before scoring. This measures the *shape* of the depth map and forgives a wrong overall scale.
- **Right panel, "raw metric depth":** predictions are scored as-is, in metres. This is what a robot would actually get. The teacher only outputs relative depth, so it appears only in the left panel.

## Plots

### AbsRel: [`absrel.png`](absrel.png)

![AbsRel vs severity](absrel.png)

Mean relative depth error, |predicted − true| / true. **Lower is better**: 0.05 means 5 % off on average. In raw depth (right), `nomurk` and the held-out runs climb steeply with murk, while `base` and `stereo_only` stay near the altitude plane. With alignment (left), the teacher is best on clear water but degrades past severity 5, and the murk-trained students overtake it at 7–8.

### δ < 1.25: [`d1.png`](d1.png)

![delta < 1.25 vs severity](d1.png)

The share of pixels whose prediction is within a factor of 1.25 of stereo. **Higher is better**; 1.0 means every pixel. The left panel's y-axis covers only 0.995–0.998, so every aligned model is close to perfect and the differences there are tiny. The right panel shows the real spread.

### Relative degradation: [`relative_degradation.png`](relative_degradation.png)

![AbsRel relative to clean](relative_degradation.png)

Each model's AbsRel divided by its own AbsRel on clear water, so every line starts at 1.0. **Lower is better**: 1.0 means no worse than clear water, and 2.0 means the error has doubled. This removes the differences in clean accuracy and shows only robustness to murk.

### Relief RMSE: [`relief_vs_severity.png`](relief_vs_severity.png)

![Relief RMSE vs severity](relief_vs_severity.png)

The error in millimetres after removing the best-fit plane from both prediction and stereo, so it scores only the coral and rock relief, not the overall distance. **Lower is better.** The flat `plane` line is the error of predicting no relief at all (about 112 mm). A model needs to be below it to add anything over a flat seafloor.

### Relief correlation: [`relief_corr_vs_severity.png`](relief_corr_vs_severity.png)

![Relief correlation vs severity](relief_corr_vs_severity.png)

The correlation between predicted and true plane-removed relief. **Higher is better**: 1 is perfect, and 0 means none of the relief is captured (`plane` is always 0). The teacher on clear water reaches about 0.58. The students reach about 0.2–0.37, and `nomurk` drops towards 0 as murk rises.

### Accuracy against compute: [`cost.png`](cost.png) (aligned) and [`cost_raw.png`](cost_raw.png) (raw)

![Accuracy vs compute, aligned](cost.png)

![Accuracy vs compute, raw](cost_raw.png)

A grid of scatter plots:
- **Rows:** severity 0, 5 and 8 (`s0`, `s5`, `s8`), in-range murk only.
- **Left three columns:** AbsRel. **Right three columns:** relief RMSE.
- **x-axes (log scale):** parameters, GFLOPs per image, and batch-1 GPU latency in ms.

**Lower-left is best** in every panel: accurate and cheap. The `plane` baseline has zero parameters and FLOPs, so it is drawn at the left edge and tagged "0". The students (about 3.6M parameters, 4.9 GFLOPs, 1–3 ms) sit about 11× below the teacher in compute (24.8M parameters, 53.6 GFLOPs, 11.8 ms).

In `cost_raw.png` all the students have the same size, so the Parameters and GFLOPs axes span a narrow range and their tick labels overlap. The values are in [`cost.csv`](cost.csv).
