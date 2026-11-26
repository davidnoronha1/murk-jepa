"""Collect murk-sweep results into one table and plot.

Usage: PYTHONPATH=src python scripts/make_report.py [--results results] [--out results/report]
Reads <results>/<group>/<method>/recall.csv (overall rows, footprint_iou_0.1) and checkpoint params.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = [  # (path under results, label, params (M), colour, linestyle)
    ("murk_full448/anyloc", "AnyLoc ViT-G VLAD @448", 1136, "#c0582b", "-"),
    ("murk_full448/dinov2_cls", "DINOv2 ViT-B CLS @448", 86, "#2a6f97", "-"),
    ("murk_full160/dinov2_cls", "DINOv2 ViT-B CLS @160", 86, "#2a6f97", "--"),
    ("murk_full160/jepa_vicreg", "JEPA+VICReg (self-sup)", 3, "#9bbf85", ":"),
    ("murk_full160/jepa_sigreg", "JEPA+SIGReg (self-sup)", 3, "#9bbf85", "-."),
    ("murk_full160/contrastive", "InfoNCE (self-sup)", 3, "#b9a3d6", ":"),
    ("murk_full160/temporal", "Temporal JEPA (self-sup)", 3, "#9bbf85", "--"),
    ("murk_full160/distill_jepa", "Distill, JEPA-style", 3, "#2e7d32", "-"),
    ("murk_full160/distill_contrastive", "Distill, contrastive", 3, "#6a3fa0", "-"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/report"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, fig, ax = [], *plt.subplots(figsize=(8.5, 5))
    for path, label, params, colour, ls in RUNS:
        f = args.results / path / "recall.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[(d.site == "overall") & (d.criterion == "footprint_iou_0.1")].sort_values("severity")
        r1 = 100 * d.set_index("severity")["recall@1"]
        rows.append({"method": label, "params_M": params, **{f"s{int(s)}": round(v, 2) for s, v in r1.items()},
                     "retained_s8_%": round(100 * r1.get(8, float("nan")) / r1.get(0, float("nan")), 1)})
        ax.plot(r1.index, r1.values, marker="o", ms=3.5, color=colour, ls=ls, label=f"{label} ({params}M)")
    ax.axvspan(5.5, 8.4, color="0.93", zorder=0)
    ax.set(xlabel="Murk severity (queries only)", ylabel="Recall@1 (%)", xticks=range(9), xlim=(-0.3, 8.3), ylim=(0, None),
           title="SEALOC held-out site 1 · pairwise protocol · footprint IoU ≥ 0.1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out / "murk_all_methods.png", dpi=140)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.md").write_text(table.to_markdown(index=False))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
