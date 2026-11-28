"""Plot Murk-Depth robustness and inference costs from an evaluation directory."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#2e7d32", "#2a6f97", "#c0582b", "#6a3fa0", "#83723b", "#477d80"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
ALIGNED = "Per-image affine fit to stereo (inverse depth)"
RAW = "Raw metric depth (no stereo alignment)"
COSTS = [("params", "Parameters"), ("gflops", "GFLOPs"),
         ("latency_ms_bs1", "Batch-1 latency (ms)")]
COST_METRICS = [("absrel", "AbsRel"), ("relief_mm", "Relief RMSE (mm)")]


def save(fig, out, name, rect=None):
    fig.tight_layout(rect=rect)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def curves(aligned, raw, colors, out, metric, ylabel, name, normalize=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, results, title in zip(axes, (aligned, raw), (ALIGNED, RAW)):
        has_held_out = False
        for model, rows in results.groupby("model"):
            baseline = rows.loc[(rows.severity == 0) & ~rows.held_out, metric]
            for held, data in rows.groupby("held_out"):
                data = data.sort_values("severity")
                y = data[metric]
                if normalize:
                    if baseline.empty or not np.isfinite(baseline.iloc[0]) or baseline.iloc[0] <= 0:
                        continue
                    y = y / baseline.iloc[0]
                label = f"{model}, held-out murk" if held else model
                ax.plot(data.severity, y, color=colors[model], ls="--" if held else "-",
                        marker="s" if held else "o", ms=4, label=label)
                has_held_out |= held
        if metric == "relief_mm" and not results.empty and "plane" not in results.model.values:
            ax.axhline(results.relief_gt_rms.mean() * 1000, color="0.3", ls=":",
                       label="No-relief reference")
        ax.axvspan(5.5, 8.4, color="0.93", zorder=0)
        ax.set(title=title, xlabel="Murk severity", ylabel=ylabel, xticks=range(9), xlim=(-.3, 8.3))
        ax.grid(alpha=.3)
        handles, labels = ax.get_legend_handles_labels()
        legend = [handle for handle, label in zip(handles, labels) if not label.endswith(", held-out murk")]
        if has_held_out:
            legend.append(plt.Line2D([], [], color="0.3", ls="--", marker="s", ms=4,
                                     label="Held-out murk parameters"))
        if legend:
            ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8, ncol=3)
        elif results.empty:
            ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center")
    save(fig, out, name)


def cost_plot(results, cost, colors, out, title, name):
    rows = results.loc[~results.held_out].merge(cost, on="model", validate="many_to_one")
    markers = {model: MARKERS[i % len(MARKERS)] for i, model in enumerate(colors)}
    fig, axes = plt.subplots(3, 6, figsize=(17, 7.8), sharey=False)
    fig.suptitle(f"{title} · In-range murk")
    for severity, axes_row in zip((0, 5, 8), axes):
        data = rows[rows.severity == severity]
        for offset, (metric, ylabel) in enumerate(COST_METRICS):
            start = offset * len(COSTS)
            for i, (field, label) in enumerate(COSTS):
                ax = axes_row[start + i]
                if ax is not axes[0, start]:
                    ax.sharey(axes[0, start])
                ax.set(xlabel=label, xscale="log")
                if i == 0:
                    ax.set_ylabel(f"s{severity} {ylabel}")
                else:
                    ax.tick_params(labelleft=False)
                ax.grid(alpha=.3)
                positive = data.loc[np.isfinite(data[field]) & (data[field] > 0), field]
                limits = (positive.min() / 2, positive.max() * 2) if len(positive) else (.1, 10)
                ax.set_xlim(*limits)
                if data.empty:
                    ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center")
                for row in data.to_dict("records"):
                    x, y, model = row[field], row[metric], row["model"]
                    if not np.isfinite([x, y]).all() or x < 0:
                        continue
                    style = dict(facecolors="none", edgecolors=colors[model], marker=markers[model])
                    if x == 0:
                        ax.scatter(.025, y, transform=ax.get_yaxis_transform(), **style)
                        ax.text(.045, y, "0", transform=ax.get_yaxis_transform(), fontsize=7)
                    else:
                        ax.scatter(x, y, **style)
    handles = [plt.Line2D([], [], color=colors[model], marker=markers[model], markerfacecolor="none",
                          ls="", label=model)
               for model in rows.model.unique()]
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95), ncol=len(handles))
    save(fig, out, name, rect=(0, 0, 1, .9))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(args.results / "results.csv")
    results["relief_mm"] = 1000 * results.relief_rmse
    cost = pd.read_csv(args.results / "cost.csv")
    aligned = results[results["align"] == "affine_inv"]
    raw = results[results["align"] == "none"]
    colors = {model: PALETTE[i % len(PALETTE)] for i, model in enumerate(results.model.unique())}

    curves(aligned, raw, colors, out, "absrel", "AbsRel", "absrel")
    curves(aligned, raw, colors, out, "relief_mm", "Relief RMSE (mm)", "relief_vs_severity")
    curves(aligned, raw, colors, out, "relief_corr", "Relief correlation", "relief_corr_vs_severity")
    curves(aligned, raw, colors, out, "d1", "Fraction with δ < 1.25", "d1")
    curves(aligned, raw, colors, out, "absrel", "AbsRel / clean AbsRel", "relative_degradation", normalize=True)
    cost_plot(aligned, cost, colors, out, ALIGNED, "cost")
    cost_plot(raw, cost, colors, out, RAW, "cost_raw")


if __name__ == "__main__":
    main()
