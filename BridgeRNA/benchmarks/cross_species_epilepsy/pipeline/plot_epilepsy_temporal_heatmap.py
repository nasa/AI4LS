#!/usr/bin/env python3
"""Create a temporal Bridge-head/GSEA heatmap from frozen saved results only."""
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PHASES = ["Acute", "Intermediate", "Chronic"]


def display(name: str) -> str:
    return {
        "TNF-alpha Signaling via NF-kB": "TNFα signaling via NF-κB",
        "IL-6/JAK/STAT3 Signaling": "IL-6 / JAK / STAT3 signaling",
        "Interferon Gamma Response": "Interferon-γ response",
        "Interferon Alpha Response": "Interferon-α response",
        "Reactive Oxygen Species Pathway": "Reactive oxygen species",
        "Unfolded Protein Response": "Unfolded protein response",
        "Oxidative Phosphorylation": "Oxidative phosphorylation",
        "Fatty Acid Metabolism": "Fatty-acid metabolism",
        "Pperoxisome": "Peroxisome",
        "Cholesterol Homeostasis": "Cholesterol homeostasis",
        "heme Metabolism": "Heme metabolism",
        "mTORC1 Signaling": "mTORC1 signaling",
        "PI3K/AKT/mTOR  Signaling": "PI3K / AKT / mTOR signaling",
        "TGF-beta Signaling": "TGF-β signaling",
        "Wnt-beta Catenin Signaling": "WNT / β-catenin signaling",
        "KRAS Signaling Up": "KRAS signaling UP",
        "KRAS Signaling Dn": "KRAS signaling DN",
    }.get(name, name)


def load_table(results: Path) -> pd.DataFrame:
    path = results / "epilepsy_energy_three_phase_hallmark_states_intensity_ordered.csv"
    table = pd.read_csv(path).sort_values("intensity_order").reset_index(drop=True)
    required = {
        f"{method}_{phase.lower()}{suffix}"
        for method in ("bridge", "gsea")
        for phase in PHASES
        for suffix in ("", "_supported")
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Missing required saved columns: {sorted(missing)}")
    assert table.hallmark.is_unique
    return table


def plot(table: pd.DataFrame, outbase: Path) -> None:
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "disease_delta", ["#315a9c", "#f7f7f7", "#b83b32"], N=256)
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 12.4), sharey=True)
    fig.subplots_adjust(left=.31, right=.94, bottom=.12, top=.88, wspace=.34)
    method_specs = [
        ("bridge", "Frozen Bridge Hallmark head", "Disease − matched-control score"),
        ("gsea", "Conventional Hallmark GSEA", "Normalized enrichment score (NES)"),
    ]
    images = []
    for ax, (prefix, title, unit) in zip(axes, method_specs):
        values = table[[f"{prefix}_{p.lower()}" for p in PHASES]].to_numpy(float)
        supported = table[[f"{prefix}_{p.lower()}_supported" for p in PHASES]].to_numpy(bool)
        vmax = float(np.nanmax(np.abs(values)))
        image = ax.imshow(values, cmap=cmap, norm=mpl.colors.TwoSlopeNorm(0, -vmax, vmax),
                          aspect="auto", interpolation="nearest")
        images.append((image, unit))
        # White dots make the inferential status visible without obscuring color.
        sy, sx = np.where(supported)
        ax.scatter(sx, sy, s=27, facecolor="white", edgecolor="#242424", linewidth=.65,
                   zorder=3)
        ax.set_xticks(np.arange(3), PHASES, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=13)
        ax.set_xlabel("Mouse epilepsy phase", fontsize=10)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(table), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.35)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="y", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=.045,
                            pad=.055, aspect=25)
        cbar.set_label(unit, fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

    axes[0].set_yticks(np.arange(len(table)), [display(x) for x in table.hallmark], fontsize=8.6)
    fig.text(.025, .70, "strongest fading Bridge trajectories", rotation=90,
             ha="center", va="center", fontsize=8.8, fontweight="bold", color="#7b3b35")
    fig.text(.025, .31, "strongest increasing Bridge trajectories", rotation=90,
             ha="center", va="center", fontsize=8.8, fontweight="bold", color="#405d82")

    fig.suptitle("Mouse epilepsy functional programs across Acute, Intermediate, and Chronic phases",
                 fontsize=15.5, fontweight="bold", y=.965)
    fig.text(.5, .925,
             "Each cell is kainate minus its phase-matched vehicle control; red = higher and blue = lower in epilepsy",
             ha="center", fontsize=9.5)
    support = Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
                     markeredgecolor="#242424", markersize=5.5,
                     label="dot: supported by saved method-specific criterion")
    fig.legend(handles=[support], loc="lower center", bbox_to_anchor=(.5, .047), frameon=False,
               fontsize=8.8)
    fig.text(.5, .018,
             "Rows are ordered once by the Bridge Acute→Chronic linear trend; GSEA uses the same order. Color scales are centered at zero but are method-specific because Bridge scores and NES are not directly comparable.",
             ha="center", fontsize=8.1)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark_root.resolve()
    results = root / "results" / "hallmark_head"
    figures = root / "figures" / "hallmark_head"
    figures.mkdir(parents=True, exist_ok=True)
    table = load_table(results)
    outbase = figures / "epilepsy_temporal_bridge_gsea_heatmap"
    plot(table, outbase)
    provenance = {
        "analysis": "visualization_only_from_saved_results",
        "input": str(results / "epilepsy_energy_three_phase_hallmark_states_intensity_ordered.csv"),
        "row_order": "ascending Bridge linear slope across Acute, Intermediate, Chronic",
        "cell_definition": "mouse kainate minus phase-matched vehicle control",
        "color_scaling": "separate symmetric zero-centered raw-value scales for Bridge and GSEA",
        "support": {
            "Bridge": "saved biological-sample bootstrap 95% interval excludes zero",
            "GSEA": "saved FDR q<0.05",
        },
    }
    (results / "epilepsy_temporal_bridge_gsea_heatmap_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
