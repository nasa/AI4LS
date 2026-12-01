#!/usr/bin/env python3
"""Plot prespecified epilepsy-relevant Hallmarks across all mouse phases.

Visualization only: reads saved Bridge-head, bootstrap, and GSEA results.
Pathways are grouped by biological interpretation rather than selected by the
observed effects. Filled markers indicate the method's existing support rule.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


GROUPS = {
    "Seizure injury / inflammation": [
        "TNF-alpha Signaling via NF-kB", "Inflammatory Response",
        "IL-6/JAK/STAT3 Signaling", "Interferon Gamma Response",
        "Interferon Alpha Response", "Complement",
        "Reactive Oxygen Species Pathway", "Apoptosis", "p53 Pathway",
        "Unfolded Protein Response",
    ],
    "Energy / redox metabolism": [
        "Oxidative Phosphorylation", "Fatty Acid Metabolism", "Pperoxisome",
        "Glycolysis", "Cholesterol Homeostasis", "Hypoxia", "heme Metabolism",
    ],
    "Growth / injury signaling": [
        "mTORC1 Signaling", "PI3K/AKT/mTOR  Signaling", "TGF-beta Signaling",
        "KRAS Signaling Up", "KRAS Signaling Dn",
    ],
}
GROUP_COLORS = {
    "Seizure injury / inflammation": "#f8e8e5",
    "Energy / redox metabolism": "#e8f1f8",
    "Growth / injury signaling": "#efeafa",
}
PHASES = [
    ("Acute", "#b33b2e", "o"),
    ("Intermediate", "#df8f2d", "s"),
    ("Chronic", "#65539b", "D"),
]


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


def build_table(results: Path) -> pd.DataFrame:
    head = pd.read_csv(results / "direct_hallmark_head_deltas.csv")
    unc = pd.read_csv(results / "strict_individual_hallmarks.csv")
    gsea = pd.read_csv(results / "conventional_hallmark_gsea.csv").query("species == 'mouse'")
    rows = []
    order = 0
    for group, terms in GROUPS.items():
        for term in terms:
            order += 1
            row = {"display_order": order, "biological_group": group, "hallmark": term}
            for phase, *_ in PHASES:
                hp = head.query("phase == @phase and hallmark == @term").iloc[0]
                up = unc.query("phase == @phase and hallmark == @term").iloc[0]
                gp = gsea.query("phase == @phase and hallmark == @term").iloc[0]
                key = phase.lower()
                row[f"bridge_{key}"] = hp.mouse_delta
                row[f"bridge_{key}_supported"] = bool(
                    up.mouse_delta_ci_low > 0 or up.mouse_delta_ci_high < 0)
                row[f"gsea_{key}"] = gp.nes
                row[f"gsea_{key}_supported"] = bool(gp.fdr_q < .05)
            rows.append(row)
    table = pd.DataFrame(rows)
    bridge_cols = [f"bridge_{phase.lower()}" for phase, *_ in PHASES]
    table["bridge_phase_swing"] = table[bridge_cols].max(axis=1) - table[bridge_cols].min(axis=1)
    group_order = {group: i for i, group in enumerate(GROUPS)}
    table["group_order"] = table.biological_group.map(group_order)
    # Preserve the prespecified biological blocks, but order pathways within
    # each block by the magnitude of their saved Bridge phase-to-phase swing.
    # GSEA is deliberately shown in this same Bridge-derived order.
    table = table.sort_values(
        ["group_order", "bridge_phase_swing", "hallmark"],
        ascending=[True, False, True], kind="stable").reset_index(drop=True)
    table["display_order"] = np.arange(1, len(table) + 1)
    return table.drop(columns="group_order")


def plot(table: pd.DataFrame, outbase: Path):
    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 13.2), sharey=True)
    fig.subplots_adjust(left=.25, right=.97, bottom=.12, top=.84, wspace=.10)
    specs = [
        ("bridge", "Frozen Bridge Hallmark head", "Disease − matched-control score"),
        ("gsea", "Conventional Hallmark GSEA", "Normalized enrichment score (NES)"),
    ]
    bounds = np.cumsum([len(x) for x in GROUPS.values()])
    starts = np.r_[0, bounds[:-1]]
    for ax, (prefix, title, unit) in zip(axes, specs):
        all_values = np.concatenate([table[f"{prefix}_{p.lower()}"].to_numpy() for p, *_ in PHASES])
        limit = 1.10 * np.abs(all_values).max()
        for start, end, group in zip(starts, bounds, GROUPS):
            ax.axhspan(start - .5, end - .5, color=GROUP_COLORS[group], zorder=0)
        for line in np.arange(-.5, len(table), 1):
            ax.axhline(line, color="white", lw=.8, zorder=1)
        for boundary in bounds[:-1]:
            ax.axhline(boundary - .5, color="#404040", lw=2.1, zorder=2)
        ax.axvline(0, color="#303030", lw=1.25, zorder=2)
        vals = [table[f"{prefix}_{p.lower()}"].to_numpy() for p, *_ in PHASES]
        for yi, rowvals in enumerate(zip(*vals)):
            ax.plot(rowvals, [yi] * len(rowvals), color="#aaa", lw=1.5, zorder=2)
        for (phase, color, marker), phase_vals in zip(PHASES, vals):
            support = table[f"{prefix}_{phase.lower()}_supported"].to_numpy()
            ax.scatter(phase_vals[support], y[support], s=66, color=color, marker=marker,
                       edgecolor="white", linewidth=.8, zorder=4, label=phase)
            ax.scatter(phase_vals[~support], y[~support], s=66, facecolor="white", marker=marker,
                       edgecolor=color, linewidth=1.5, zorder=4)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel(f"Mouse kainate − phase-matched control ({unit})\n← lower in epilepsy     higher in epilepsy →")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=50)
        ax.grid(axis="x", color="#d8d8d8", lw=.7)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    axes[0].set_yticks(y, [display(x) for x in table.hallmark], fontsize=8.8)
    axes[0].invert_yaxis()
    for start, end, group in zip(starts, bounds, GROUPS):
        center = (start + end - 1) / 2
        axes[0].text(-.34, center, group, transform=axes[0].get_yaxis_transform(),
                     rotation=90, ha="center", va="center", fontsize=9.5,
                     fontweight="bold", color="#343434")
    fig.suptitle("Epilepsy-relevant injury, energy, and signaling programs across mouse phases",
                 fontsize=17, fontweight="bold", y=.965)
    support_legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555", markeredgecolor="white",
               markersize=7, label="filled: supported"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#555",
               markersize=7, label="open: unresolved"),
    ]
    group_legend = [Patch(facecolor=GROUP_COLORS[g], edgecolor="none", label=g) for g in GROUPS]
    fig.legend(handles=support_legend + group_legend, loc="lower center", bbox_to_anchor=(.5, .045),
               frameon=False, ncol=5, fontsize=8.3)
    fig.text(.5, .018,
             "Within each prespecified biological block, pathways are ordered by the widest Bridge phase swing; GSEA uses the identical row order. Bridge support: biological-sample bootstrap interval excludes zero; GSEA support: FDR q<0.05.",
             ha="center", fontsize=8.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def plot_intensity_ordered(table: pd.DataFrame, outbase: Path):
    """Plot the same fixed pathway panel ordered by its Bridge temporal trend.

    Ordering is based only on the linear slope of the three saved Bridge mouse
    deltas (Acute=0, Intermediate=1, Chronic=2). The identical order is then
    used for GSEA so the two methods remain directly comparable.
    """
    table = table.copy()
    phase_index = np.arange(3, dtype=float)
    bridge_matrix = table[["bridge_acute", "bridge_intermediate", "bridge_chronic"]].to_numpy()
    table["bridge_temporal_slope"] = np.array([
        np.polyfit(phase_index, values, 1)[0] for values in bridge_matrix
    ])
    table["bridge_chronic_minus_acute"] = table.bridge_chronic - table.bridge_acute
    table = table.sort_values(
        ["bridge_temporal_slope", "bridge_chronic_minus_acute", "hallmark"],
        kind="stable",
    ).reset_index(drop=True)
    table["intensity_order"] = np.arange(1, len(table) + 1)

    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 13.2), sharey=True)
    fig.subplots_adjust(left=.25, right=.97, bottom=.13, top=.84, wspace=.10)
    specs = [
        ("bridge", "Frozen Bridge Hallmark head", "Disease − matched-control score"),
        ("gsea", "Conventional Hallmark GSEA", "Normalized enrichment score (NES)"),
    ]
    # A neutral background keeps the rank order visually primary; the end labels
    # explain that rows progress from fading to increasing Bridge predictions.
    for ax, (prefix, title, unit) in zip(axes, specs):
        for line in np.arange(-.5, len(table), 1):
            ax.axhline(line, color="#ededed", lw=.8, zorder=1)
        ax.axvline(0, color="#303030", lw=1.25, zorder=2)
        vals = [table[f"{prefix}_{p.lower()}"].to_numpy() for p, *_ in PHASES]
        limit = 1.10 * np.abs(np.concatenate(vals)).max()
        for yi, rowvals in enumerate(zip(*vals)):
            ax.plot(rowvals, [yi] * len(rowvals), color="#aaa", lw=1.5, zorder=2)
        for (phase, color, marker), phase_vals in zip(PHASES, vals):
            support = table[f"{prefix}_{phase.lower()}_supported"].to_numpy()
            ax.scatter(phase_vals[support], y[support], s=66, color=color, marker=marker,
                       edgecolor="white", linewidth=.8, zorder=4, label=phase)
            ax.scatter(phase_vals[~support], y[~support], s=66, facecolor="white", marker=marker,
                       edgecolor=color, linewidth=1.5, zorder=4)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel(f"Mouse kainate − phase-matched control ({unit})\n← lower in epilepsy     higher in epilepsy →")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=50)
        ax.grid(axis="x", color="#d8d8d8", lw=.7)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    axes[0].set_yticks(y, [display(x) for x in table.hallmark], fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].annotate(
        "Fades from Acute → Chronic", xy=(-.30, .995), xycoords="axes fraction",
        xytext=(-.30, .86), textcoords="axes fraction", ha="center", va="top",
        rotation=90, fontsize=9.5, fontweight="bold", color="#7b3b35",
        arrowprops=dict(arrowstyle="-|>", color="#7b3b35", lw=1.3),
    )
    axes[0].annotate(
        "Increases from Acute → Chronic", xy=(-.30, .005), xycoords="axes fraction",
        xytext=(-.30, .14), textcoords="axes fraction", ha="center", va="bottom",
        rotation=90, fontsize=9.5, fontweight="bold", color="#405d82",
        arrowprops=dict(arrowstyle="-|>", color="#405d82", lw=1.3),
    )
    fig.suptitle("Epilepsy-relevant programs ordered by Bridge temporal intensity change",
                 fontsize=17, fontweight="bold", y=.965)
    support_legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555", markeredgecolor="white",
               markersize=7, label="filled: supported"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#555",
               markersize=7, label="open: unresolved"),
    ]
    fig.legend(handles=support_legend, loc="lower center", bbox_to_anchor=(.5, .055),
               frameon=False, ncol=2, fontsize=8.5)
    fig.text(.5, .025,
             "Rows are ordered once by the Bridge linear trend across Acute, Intermediate, and Chronic; GSEA uses the same order. Filled markers follow the saved method-specific support rules.",
             ha="center", fontsize=8.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.benchmark_root.resolve()
    results = root / "results" / "hallmark_head"
    figures = root / "figures" / "hallmark_head"
    table = build_table(results)
    table.to_csv(results / "epilepsy_energy_three_phase_hallmark_states.csv", index=False)
    plot(table, figures / "epilepsy_energy_three_phase_hallmark_states")
    intensity_table = plot_intensity_ordered(
        table, figures / "epilepsy_energy_three_phase_hallmark_states_intensity_ordered")
    intensity_table.to_csv(
        results / "epilepsy_energy_three_phase_hallmark_states_intensity_ordered.csv", index=False)
    provenance = {
        "analysis": "visualization_only_from_saved_results",
        "pathway_selection": GROUPS,
        "selection_rule": "prespecified epilepsy-relevant biological blocks; no observed values used",
        "within_block_ordering": "descending max-minus-min Bridge delta across Acute, Intermediate, and Chronic; identical order used for GSEA",
        "intensity_ordered_figure": {
            "ordering": "ascending Bridge linear slope across Acute=0, Intermediate=1, Chronic=2",
            "interpretation": "strongest fading programs at top; strongest increasing programs at bottom",
            "comparison_rule": "the GSEA panel uses the identical Bridge-derived row order",
        },
        "support": {
            "Bridge": "saved biological-sample bootstrap 95% interval excludes zero",
            "GSEA": "saved FDR q<0.05",
        },
        "inputs": [
            str(results / "direct_hallmark_head_deltas.csv"),
            str(results / "strict_individual_hallmarks.csv"),
            str(results / "conventional_hallmark_gsea.csv"),
        ],
    }
    (results / "epilepsy_energy_three_phase_hallmark_states_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
