#!/usr/bin/env python3
"""Visualize the largest frozen Bridge Hallmark effects beside conventional GSEA.

This is a visualization-only analysis. Pathways are selected without reference
to GSEA: the ten largest positive and ten largest negative mouse Bridge-head
effects across the three prespecified phases are retained. Saved values and
saved uncertainty/significance results are displayed unchanged.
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


PHASES = ["Acute", "Intermediate", "Chronic"]
COLS = ["Human MTLE", "Mouse acute", "Mouse intermediate", "Mouse chronic"]


def display_name(name: str) -> str:
    replacements = {
        "Pperoxisome": "Peroxisome",
        "TNF-alpha Signaling via NF-kB": "TNFα signaling via NF-κB",
        "IL-6/JAK/STAT3 Signaling": "IL-6 / JAK / STAT3 signaling",
        "Wnt-beta Catenin Signaling": "WNT / β-catenin signaling",
        "Oxidative Phosphorylation": "Oxidative phosphorylation",
        "Unfolded Protein Response": "Unfolded protein response",
        "Reactive Oxygen Species Pathway": "Reactive oxygen species pathway",
        "Pancreas Beta Cells": "Pancreas beta-cell signature",
        "Myc Targets V1": "MYC targets V1",
        "Myc Targets V2": "MYC targets V2",
        "KRAS Signaling Dn": "KRAS signaling DN",
        "UV Response Up": "UV-response UP",
    }
    return replacements.get(name, name)


def load_tables(results: Path):
    head = pd.read_csv(results / "direct_hallmark_head_deltas.csv")
    uncertainty = pd.read_csv(results / "strict_individual_hallmarks.csv")
    gsea = pd.read_csv(results / "conventional_hallmark_gsea.csv")
    assert head.shape[0] == 150 and head.hallmark.nunique() == 50
    assert set(PHASES) == set(head.phase)
    return head, uncertainty, gsea


def select_pathways(head: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    mouse = head.pivot(index="hallmark", columns="phase", values="mouse_delta").loc[:, PHASES]
    summary = pd.DataFrame(index=mouse.index)
    summary["max_positive"] = mouse.max(axis=1)
    summary["min_negative"] = mouse.min(axis=1)
    up = summary.nlargest(10, "max_positive").index.tolist()
    down = summary.nsmallest(10, "min_negative").index.tolist()
    assert not set(up) & set(down)
    order = up + down
    selection = summary.loc[order].reset_index().rename(columns={"index": "hallmark"})
    selection.insert(0, "display_order", range(1, len(selection) + 1))
    selection["selection_group"] = ["largest positive Bridge effect"] * 10 + [
        "largest negative Bridge effect"
    ] * 10
    return order, selection


def matrices(order, head, uncertainty, gsea):
    human_g = gsea.query("species == 'human'").drop_duplicates("hallmark").set_index("hallmark")
    human_h = head.query("phase == 'Acute'").set_index("hallmark")
    gm = pd.DataFrame(index=order, columns=COLS, dtype=float)
    hm = pd.DataFrame(index=order, columns=COLS, dtype=float)
    gs = pd.DataFrame(False, index=order, columns=COLS)
    hs = pd.DataFrame(False, index=order, columns=COLS)
    gm[COLS[0]] = human_g.reindex(order).nes
    gs[COLS[0]] = human_g.reindex(order).fdr_q < 0.05
    hm[COLS[0]] = human_h.reindex(order).human_delta
    # Human uncertainty is phase-invariant; use the saved acute bootstrap interval.
    hu = uncertainty.query("phase == 'Acute'").set_index("hallmark").reindex(order)
    hs[COLS[0]] = (hu.human_delta_ci_low > 0) | (hu.human_delta_ci_high < 0)
    for phase, col in zip(PHASES, COLS[1:]):
        gp = gsea.query("species == 'mouse' and phase == @phase").set_index("hallmark").reindex(order)
        hp = head.query("phase == @phase").set_index("hallmark").reindex(order)
        up = uncertainty.query("phase == @phase").set_index("hallmark").reindex(order)
        gm[col], gs[col] = gp.nes, gp.fdr_q < 0.05
        hm[col] = hp.mouse_delta
        hs[col] = (up.mouse_delta_ci_low > 0) | (up.mouse_delta_ci_high < 0)
    assert np.isfinite(gm).all().all() and np.isfinite(hm).all().all()
    return gm, hm, gs, hs


def heatmap(ax, matrix, support, title, cbar_label, show_labels=True):
    limit = float(np.abs(matrix.to_numpy()).max())
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xticks(range(4), COLS, rotation=26, ha="right")
    ax.set_yticks(range(len(matrix)))
    ax.set_yticklabels([display_name(x) for x in matrix.index] if show_labels else [])
    ax.tick_params(axis="both", length=0, labelsize=8.5)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(matrix), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.7, alpha=.85)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axhline(9.5, color="#252525", linewidth=1.8)
    for i in range(len(matrix)):
        for j in range(4):
            value = matrix.iloc[i, j]
            color = "white" if abs(value) > .56 * limit else "#222222"
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=6.8,
                    color=color, fontweight="bold" if support.iloc[i, j] else "normal")
            if support.iloc[i, j]:
                ax.text(j + .39, i - .31, "•", ha="center", va="center", fontsize=9,
                        color="#111111")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = ax.figure.colorbar(image, ax=ax, fraction=.042, pad=.025)
    cbar.set_label(cbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark_root.resolve()
    results = root / "results" / "hallmark_head"
    figures = root / "figures" / "hallmark_head"
    figures.mkdir(parents=True, exist_ok=True)
    head, uncertainty, gsea = load_tables(results)
    order, selection = select_pathways(head)
    gm, hm, gs, hs = matrices(order, head, uncertainty, gsea)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 10.5), gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=.22, right=.94, bottom=.15, top=.87, wspace=.18)
    heatmap(axes[0], gm, gs, "Conventional Hallmark GSEA", "Normalized enrichment score (NES)")
    heatmap(axes[1], hm, hs, "Frozen Bridge Hallmark head", "Disease − matched-control score",
            show_labels=False)
    axes[1].text(1.11, .75, "Largest positive\nBridge effects", transform=axes[1].transAxes,
                 rotation=90, ha="left", va="center", fontsize=9, fontweight="bold", color="#9f2f25")
    axes[1].text(1.11, .25, "Largest negative\nBridge effects", transform=axes[1].transAxes,
                 rotation=90, ha="left", va="center", fontsize=9, fontweight="bold", color="#315b86")
    fig.suptitle("Largest predicted Hallmark-state changes in the mouse epilepsy time course",
                 fontsize=16, fontweight="bold")
    fig.text(.5, .055,
             "Pathways are the ten largest positive and ten largest negative mouse Bridge-head effects across all phases; "
             "GSEA was not used for selection. • marks GSEA FDR q<0.05 or a Bridge biological-sample bootstrap interval excluding zero. "
             "Numerical scales are method-specific and should not be compared directly.",
             ha="center", va="bottom", fontsize=8.4, wrap=True)
    base = figures / "largest_bridge_hallmark_effects_vs_gsea"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)

    values = selection.copy()
    for prefix, matrix, support in (("gsea_nes", gm, gs), ("bridge_delta", hm, hs)):
        for col in COLS:
            key = col.lower().replace(" ", "_")
            values[f"{prefix}_{key}"] = matrix[col].to_numpy()
            values[f"{prefix}_{key}_supported"] = support[col].to_numpy()
    values.to_csv(results / "largest_bridge_hallmark_effects_vs_gsea.csv", index=False)
    provenance = {
        "analysis": "visualization_only",
        "inputs": [
            str(results / "direct_hallmark_head_deltas.csv"),
            str(results / "strict_individual_hallmarks.csv"),
            str(results / "conventional_hallmark_gsea.csv"),
        ],
        "selection": "Union of ten largest positive and ten largest negative mouse Bridge-head deltas across Acute, Intermediate, and Chronic; GSEA not used for selection.",
        "support_marks": "GSEA: saved FDR q<0.05. Bridge: saved biological-sample bootstrap 95% interval excludes zero.",
        "limitations": "GSEA NES and Bridge-head delta are different quantities on different scales. Selection describes Bridge extremes and is not an inferential test of superiority.",
    }
    (results / "largest_bridge_hallmark_effects_vs_gsea_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(values[["display_order", "hallmark", "selection_group"]].to_string(index=False))
    print(base)


if __name__ == "__main__":
    main()
