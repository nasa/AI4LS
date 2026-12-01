#!/usr/bin/env python3
"""Summarize zero-shot mouse Hallmark recovery from frozen MTLE results.

Visualization-only: reads saved GSEA and direct Hallmark-head result tables.
No inference, enrichment, resampling, or hypothesis testing is performed.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PHASES = ["Acute", "Intermediate", "Chronic"]
PHASE_COLORS = {"Acute": "#c94f44", "Intermediate": "#d98b3a", "Chronic": "#4c78a8"}
TRAJECTORY_TERMS = [
    "Unfolded Protein Response",
    "Apoptosis",
    "Reactive Oxygen Species Pathway",
    "TNF-alpha Signaling via NF-kB",
]
SHORT = {
    "Unfolded Protein Response": "Unfolded Protein Response",
    "Apoptosis": "Apoptosis",
    "Reactive Oxygen Species Pathway": "Reactive Oxygen Species",
    "TNF-alpha Signaling via NF-kB": "TNFα / NF-κB",
}


def metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "same_sign_fraction": float(np.mean(np.sign(x) == np.sign(y))),
    }


def load_frames(root: Path):
    result = root / "results" / "hallmark_head"
    gsea = pd.read_csv(result / "conventional_hallmark_gsea.csv")
    head = pd.read_csv(result / "direct_hallmark_head_deltas.csv")
    human_gsea = gsea.query("species == 'human'").drop_duplicates("hallmark").set_index("hallmark")
    rows, cross = [], []
    for phase in PHASES:
        mg = gsea.query("species == 'mouse' and phase == @phase").set_index("hallmark")
        hh = head.query("phase == @phase").set_index("hallmark")
        terms = sorted(set(mg.index) & set(hh.index) & set(human_gsea.index))
        if len(terms) != 50:
            raise ValueError(f"Expected 50 matched Hallmarks for {phase}, found {len(terms)}")
        for term in terms:
            rows.append({"phase": phase, "hallmark": term,
                         "mouse_gsea_nes": float(mg.loc[term, "nes"]),
                         "mouse_head_delta": float(hh.loc[term, "mouse_delta"]),
                         "human_gsea_nes": float(human_gsea.loc[term, "nes"]),
                         "human_head_delta": float(hh.loc[term, "human_delta"])})
        q = pd.DataFrame(rows).query("phase == @phase")
        within = metrics(q.mouse_gsea_nes.to_numpy(), q.mouse_head_delta.to_numpy())
        g_cross = metrics(q.human_gsea_nes.to_numpy(), q.mouse_gsea_nes.to_numpy())
        h_cross = metrics(q.human_head_delta.to_numpy(), q.mouse_head_delta.to_numpy())
        cross.extend([
            {"phase": phase, "comparison": "Mouse GSEA ↔ Bridge", **within},
            {"phase": phase, "comparison": "Human ↔ mouse GSEA", **g_cross},
            {"phase": phase, "comparison": "Human ↔ mouse Bridge", **h_cross},
        ])
    return pd.DataFrame(rows), pd.DataFrame(cross)


def scatter_panel(ax, q: pd.DataFrame, phase: str, xlim, ylim):
    same = np.sign(q.mouse_gsea_nes) == np.sign(q.mouse_head_delta)
    ax.axhspan(0, ylim[1], xmin=(-xlim[0])/(xlim[1]-xlim[0]), color="#2a9d8f", alpha=.035)
    ax.axhspan(ylim[0], 0, xmax=(-xlim[0])/(xlim[1]-xlim[0]), color="#2a9d8f", alpha=.035)
    ax.scatter(q.loc[~same, "mouse_gsea_nes"], q.loc[~same, "mouse_head_delta"],
               s=35, facecolors="none", edgecolors="#c64f45", linewidths=1.1, label="Opposite sign")
    ax.scatter(q.loc[same, "mouse_gsea_nes"], q.loc[same, "mouse_head_delta"],
               s=39, color="#27866a", edgecolors="white", linewidths=.45, label="Same sign")
    ax.axhline(0, color="#555", lw=.8); ax.axvline(0, color="#555", lw=.8)
    labelled = q[q.hallmark.isin(TRAJECTORY_TERMS)].sort_values("mouse_head_delta", ascending=False)
    for (_, r), ty in zip(labelled.iterrows(), np.linspace(.79, .55, len(labelled))):
        ax.annotate(SHORT[r.hallmark], (r.mouse_gsea_nes, r.mouse_head_delta),
                    xytext=(.97, ty), textcoords="axes fraction", fontsize=7.2,
                    ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=.78),
                    arrowprops=dict(arrowstyle="-", lw=.45, color="#777",
                                    connectionstyle="arc3,rad=.08"))
    m = metrics(q.mouse_gsea_nes.to_numpy(), q.mouse_head_delta.to_numpy())
    ax.text(.03, .96, f"ρ = {m['spearman']:.2f}\nsame sign = {100*m['same_sign_fraction']:.0f}%",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#dddddd", alpha=.92))
    ax.set(xlim=xlim, ylim=ylim, title=phase, xlabel="Mouse GSEA NES")
    ax.grid(color="#eeeeee", lw=.5)
    ax.spines[["top", "right"]].set_visible(False)


def trajectory_panel(ax, data: pd.DataFrame, term: str):
    q = data[data.hallmark.eq(term)].set_index("phase").reindex(PHASES)
    gsea = q.mouse_gsea_nes.to_numpy(); head = q.mouse_head_delta.to_numpy()
    # Both series are positive for these prespecified programs. Scaling each to
    # its own Acute value displays temporal persistence, not effect magnitude.
    gsea_rel, head_rel = gsea / gsea[0], head / head[0]
    x = np.arange(3)
    ax.plot(x, gsea_rel, "o-", color="#3b6fb6", lw=2, ms=5, label="GSEA")
    ax.plot(x, head_rel, "s--", color="#d05a47", lw=2, ms=5, label="Bridge head")
    ax.axhline(1, color="#aaaaaa", lw=.65, ls=":")
    ax.set_xticks(x, PHASES, fontsize=8)
    ax.set_ylim(0, max(1.22, 1.08 * max(gsea_rel.max(), head_rel.max())))
    ax.set_title(SHORT[term], fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#eeeeee", lw=.5)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark-root", type=Path, required=True)
    args = ap.parse_args(); root = args.benchmark_root.resolve()
    figures = root / "figures" / "hallmark_head"; figures.mkdir(parents=True, exist_ok=True)
    results = root / "results" / "hallmark_head"
    data, summary = load_frames(root)
    data.to_csv(results / "mouse_hallmark_recovery_values.csv", index=False)
    summary.to_csv(results / "mouse_hallmark_recovery_metrics.csv", index=False)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(17.5, 11.5))
    outer = fig.add_gridspec(2, 3, height_ratios=[1.02, 1], hspace=.42, wspace=.27,
                             left=.07, right=.97, bottom=.09, top=.90)
    xlim = (-2.55, 2.55)
    ymax = 1.08 * max(abs(data.mouse_head_delta.min()), abs(data.mouse_head_delta.max()))
    ylim = (-ymax, ymax)
    for j, phase in enumerate(PHASES):
        ax = fig.add_subplot(outer[0, j])
        scatter_panel(ax, data.query("phase == @phase"), phase, xlim, ylim)
        if j == 0: ax.set_ylabel("Mouse Bridge Hallmark Δ\n(kainate − matched control)")
        if j == 2: ax.legend(loc="lower right", fontsize=8, frameon=True)

    traj_grid = outer[1, :2].subgridspec(2, 2, hspace=.48, wspace=.24)
    for k, term in enumerate(TRAJECTORY_TERMS):
        ax = fig.add_subplot(traj_grid[k // 2, k % 2]); trajectory_panel(ax, data, term)
        if k % 2 == 0: ax.set_ylabel("Effect relative to Acute")
        if k == 1: ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.text(.345, .445, "Selected mouse pathway trajectories (each method/pathway scaled to Acute = 1)",
             ha="center", fontsize=11.5, fontweight="bold")

    ax = fig.add_subplot(outer[1, 2])
    comparisons = ["Mouse GSEA ↔ Bridge", "Human ↔ mouse GSEA", "Human ↔ mouse Bridge"]
    colors = ["#27866a", "#747a83", "#c64f45"]
    x = np.arange(3); width = .23
    for i, (comparison, color) in enumerate(zip(comparisons, colors)):
        q = summary[summary.comparison.eq(comparison)].set_index("phase").reindex(PHASES)
        ax.bar(x + (i - 1) * width, q.spearman, width, label=comparison, color=color)
    ax.axhline(0, color="#333", lw=.8)
    ax.set_xticks(x, PHASES); ax.set_ylim(-.75, .82)
    ax.set_ylabel("Spearman correlation across 50 Hallmarks")
    ax.set_title("Recovery of mouse biology ≠\nhuman–mouse conservation", fontweight="bold", fontsize=11.5)
    ax.grid(axis="y", color="#eeeeee", lw=.5); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", fontsize=8, frameon=False)

    fig.suptitle("Frozen Bridge Hallmark scores recover phase-resolved mouse epilepsy programs",
                 fontsize=17, fontweight="bold")
    fig.text(.5, .025,
             "All statistics are descriptive summaries of frozen outputs. The human GTEx-trained head predicts ssGSEA-like targets; "
             "mouse agreement therefore tests zero-shot transfer, not independent pathway measurement.",
             ha="center", fontsize=8.5)
    base = figures / "mouse_hallmark_recovery_summary"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(base.with_suffix("." + ext), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    provenance = {
        "analysis": "visualization-only synthesis of frozen outputs",
        "inputs": [str(results / "conventional_hallmark_gsea.csv"),
                   str(results / "direct_hallmark_head_deltas.csv")],
        "n_hallmarks": 50, "phases": PHASES,
        "trajectory_normalization": "Within each method and pathway, mouse effect divided by its Acute value; used only for temporal shape.",
        "limitations": ["GSEA and the head are not independent because the head was trained on ssGSEA-like targets.",
                        "Correlations are descriptive and do not replace the existing biological-sample or phenotype-label nulls.",
                        "Positive mouse recovery does not imply human-mouse conservation."],
    }
    (results / "mouse_hallmark_recovery_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
