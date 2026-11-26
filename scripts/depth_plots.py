"""Plot Murk-Depth robustness and inference costs from an evaluation directory."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#2e7d32", "#2a6f97", "#c0582b", "#6a3fa0", "#83723b", "#477d80"]
TEACHERS = ("teacher", "teacher_clean")


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def curves(results, colors, out, metric, ylabel, name):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for (model, align), rows in results.groupby(["model", "align"]):
        baseline = rows.loc[(rows.severity == 0) & ~rows.held_out, "absrel"]
        for held, data in rows.groupby("held_out"):
            data = data.sort_values("severity")
            y = data[metric]
            if name == "relative_degradation":
                y = y / baseline.iloc[0] if len(baseline) and baseline.iloc[0] > 0 else y * np.nan
            oracle = align == "affine_inv"
            label = model
            if model in TEACHERS:
                label += " (oracle affine)" if oracle else " (clean fit + median)"
            if held:
                label += ", held out"
            style = (0, (4, 2, 1, 2)) if oracle and held else "--" if oracle or held else "-"
            ax.plot(data.severity, y, color=colors[model], ls=style, marker="s" if held else "o",
                    ms=4, label=label)
    if metric == "relief_mm":
        ax.axhline(results.relief_gt_rms.mean() * 1000, color="0.3", ls="--", label="flat plane (no relief)")
    ax.axvspan(5.5, 8.4, color="0.93", zorder=0)
    ax.set(xlabel="Murk severity", ylabel=ylabel, xticks=range(9), xlim=(-.3, 8.3))
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, out, name)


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
    main_align = results["align"] == np.where(results.model.isin(TEACHERS), "affine_inv", "none")
    main_rows = results.loc[main_align & ~results.held_out].merge(cost, on="model", validate="many_to_one")
    selected = results[main_align | (results.model.isin(TEACHERS) & (results["align"] == "median"))]
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(selected.model.unique())}
    curves(selected, colors, out, "absrel", "AbsRel", "absrel")
    curves(selected, colors, out, "relief_mm", "Relief RMSE (mm)", "relief_vs_severity")
    curves(selected, colors, out, "relief_corr", "Relief correlation", "relief_corr_vs_severity")
    curves(selected, colors, out, "d1", "Fraction with δ < 1.25", "d1")
    curves(selected, colors, out, "absrel", "AbsRel / clean AbsRel", "relative_degradation")

    fig, axes = plt.subplots(2, 6, figsize=(21, 7), sharey="row")
    costs = [("params", "Parameters"), ("latency_ms_bs1", "Batch-1 latency (ms)")]
    panels = [(severity, field, label) for severity in (0, 5, 8) for field, label in costs]
    for axes_row, (metric, ylabel) in zip(axes, [("absrel", "AbsRel"), ("relief_mm", "Relief RMSE (mm)")]):
        for ax, (severity, field, label) in zip(axes_row, panels):
            data = main_rows[main_rows.severity == severity]
            ax.set(xlabel=label, title=f"Severity {severity}", xscale="log")
            ax.grid(alpha=.3)
            ax.set_xlim(.1, 10)  # Also gives empty and zero-only panels a valid log domain.
            positive = data.loc[data[field] > 0, field]
            if len(positive):
                ax.set_xlim(positive.min() / 2, positive.max() * 2)
            if data.empty:
                ax.text(.5, .5, "No observations", transform=ax.transAxes, ha="center")
            for row in data.to_dict("records"):
                x, y, model = row[field], row[metric], row["model"]
                if not np.isfinite([x, y]).all():
                    continue
                # Zero parameters have no log coordinate. Use the labelled margin.
                zero = x == 0
                transform = ax.get_yaxis_transform() if zero else ax.transData
                pos = (.015 if zero else x, y)
                ax.scatter(*pos, color=colors[model], transform=transform)
                ax.annotate(model + (" (0)" if zero else ""), pos, xycoords=transform,
                            xytext=(3, 4), textcoords="offset points", fontsize=7)
        axes_row[0].set_ylabel(ylabel)
    save(fig, out, "cost")


if __name__ == "__main__":
    main()
