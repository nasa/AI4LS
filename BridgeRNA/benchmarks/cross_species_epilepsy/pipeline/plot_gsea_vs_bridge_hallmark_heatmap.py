#!/usr/bin/env python3
"""Plot the frozen GSEA and direct Bridge Hallmark landscapes as aligned heatmaps.

This is a visualization-only script. It reads existing result tables, clusters
the 50 pathways once by their conventional-GSEA four-condition pattern, and
uses that fixed order for both panels. No upstream inference or statistics are
recomputed.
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
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

PHASES = ["Acute", "Intermediate", "Chronic"]
COLS = ["Human MTLE", "Mouse acute", "Mouse intermediate", "Mouse chronic"]
FOCUS_GROUPS = {
    "Immune / injury response": [
        "TNF-alpha Signaling via NF-kB", "Inflammatory Response", "IL-6/JAK/STAT3 Signaling",
        "Interferon Gamma Response", "Interferon Alpha Response", "Complement",
        "Reactive Oxygen Species Pathway", "Apoptosis",
    ],
    "Remodeling / epileptogenesis": [
        "TGF-beta Signaling", "PI3K/AKT/mTOR  Signaling", "mTORC1 Signaling", "Hypoxia",
        "Angiogenesis", "Epithelial Mesenchymal Transition", "Unfolded Protein Response",
    ],
}


def clean_name(value: str) -> str:
    value = value.removeprefix("HALLMARK_").replace("_", " ").title()
    replacements = {"Nfkb": "NF-κB", "Tnfa": "TNFα", "Il6": "IL-6", "Jak": "JAK",
                    "Stat3": "STAT3", "Il2": "IL-2", "Stat5": "STAT5", "Myc": "MYC",
                    "Kras": "KRAS", "Upr": "UPR", "Dna": "DNA", "Uv": "UV"}
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value


def build_matrices(gsea_path: Path, bridge_path: Path):
    gsea = pd.read_csv(gsea_path)
    bridge = pd.read_csv(bridge_path)
    human = gsea.query("species == 'human'").drop_duplicates("hallmark").set_index("hallmark")
    terms = human.index.tolist()
    gmat = pd.DataFrame(index=terms)
    gmat[COLS[0]] = human["nes"]
    for phase, col in zip(PHASES, COLS[1:]):
        mouse = gsea.query("species == 'mouse' and phase == @phase").set_index("hallmark")
        gmat[col] = mouse.reindex(terms)["nes"]

    bmat = pd.DataFrame(index=terms)
    for phase, col in zip(PHASES, COLS[1:]):
        frame = bridge.query("phase == @phase").set_index("hallmark").reindex(terms)
        if phase == PHASES[0]:
            bmat[COLS[0]] = frame["human_delta"]
        else:
            np.testing.assert_allclose(bmat[COLS[0]], frame["human_delta"], rtol=0, atol=1e-12)
        bmat[col] = frame["mouse_delta"]

    if gmat.shape != (50, 4) or bmat.shape != (50, 4):
        raise ValueError(f"Expected two 50x4 matrices, got {gmat.shape} and {bmat.shape}")
    if gmat.isna().any().any() or bmat.isna().any().any():
        raise ValueError("Missing values after Hallmark matching")
    return gmat, bmat


def fixed_order(gmat: pd.DataFrame) -> list[str]:
    distance = pdist(gmat.to_numpy(), metric="correlation")
    if not np.isfinite(distance).all():
        raise ValueError("Non-finite correlation distance in GSEA matrix")
    return gmat.index[leaves_list(linkage(distance, method="average"))].tolist()


def phase_metrics(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    rows = []
    human = matrix[COLS[0]].to_numpy()
    for phase, col in zip(PHASES, COLS[1:]):
        mouse = matrix[col].to_numpy()
        rows.append({
            "method": method,
            "phase": phase,
            "spearman": float(spearmanr(human, mouse).statistic),
            "cosine": float(np.dot(human, mouse) / (np.linalg.norm(human) * np.linalg.norm(mouse))),
            "same_sign_fraction": float(np.mean(np.sign(human) == np.sign(mouse))),
        })
    return pd.DataFrame(rows)


def draw_heatmap(ax, matrix: pd.DataFrame, title: str, colorbar_label: str, metrics: pd.DataFrame,
                 show_ylabels: bool):
    limit = float(np.abs(matrix.to_numpy()).max())
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit,
                      interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(range(4), COLS, rotation=28, ha="right")
    ax.set_yticks(range(50))
    ax.set_yticklabels([clean_name(x) for x in matrix.index] if show_ylabels else [])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 50, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.35, alpha=.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = ax.figure.colorbar(image, ax=ax, fraction=.035, pad=.025)
    cbar.set_label(colorbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    summary = "  ·  ".join(
        f"{r.phase[0]}: ρ={r.spearman:+.2f}, sign={100*r.same_sign_fraction:.0f}%"
        for r in metrics.itertuples()
    )
    ax.text(.5, -0.075, summary, transform=ax.transAxes, ha="center", va="top", fontsize=8)


def draw_focus_heatmap(ax, matrix: pd.DataFrame, title: str, colorbar_label: str,
                       show_ylabels: bool):
    limit = float(np.abs(matrix.to_numpy()).max())
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit,
                      interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xticks(range(4), COLS, rotation=25, ha="right")
    ax.set_yticks(range(len(matrix)))
    ax.set_yticklabels([clean_name(x) for x in matrix.index] if show_ylabels else [])
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(matrix), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.65, alpha=.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # The split is prespecified biologically, not inferred from observed values.
    split = len(next(iter(FOCUS_GROUPS.values())))
    ax.axhline(split - .5, color="#303030", lw=1.4)
    cbar = ax.figure.colorbar(image, ax=ax, fraction=.045, pad=.025)
    cbar.set_label(colorbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)


def plot_focus(gmat: pd.DataFrame, bmat: pd.DataFrame, outbase: Path):
    focus = [term for terms in FOCUS_GROUPS.values() for term in terms]
    missing = sorted(set(focus) - set(gmat.index))
    if missing:
        raise ValueError(f"Missing prespecified focus pathways: {missing}")
    gf, bf = gmat.loc[focus], bmat.loc[focus]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.2), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.22, right=.95, bottom=.16, top=.84, wspace=.22)
    draw_focus_heatmap(axes[0], gf, "Conventional Hallmark GSEA", "NES", True)
    draw_focus_heatmap(axes[1], bf, "Frozen Bridge Hallmark functional state",
                       "MTLE / kainate − matched control score", False)
    split = len(next(iter(FOCUS_GROUPS.values())))
    # Put group labels beside the panel without pathway tick labels to avoid crowding.
    axes[1].text(-.025, 1 - split / (2 * len(focus)), "Immune / injury response",
                 transform=axes[1].transAxes, rotation=90, ha="right", va="center",
                 fontsize=9, fontweight="bold", color="#8f2d24")
    axes[1].text(-.025, (len(focus) - split) / (2 * len(focus)), "Remodeling / epileptogenesis",
                 transform=axes[1].transAxes, rotation=90, ha="right", va="center",
                 fontsize=9, fontweight="bold", color="#3b5d82")
    fig.suptitle("Epilepsy-relevant Hallmark programs across human MTLE and mouse disease phases",
                 fontsize=15, fontweight="bold")
    fig.text(.5, .035,
             "The pathway panel was specified from epilepsy biology before viewing these values. "
             "Red and blue indicate positive and negative disease-associated effects; scales are method-specific.",
             ha="center", fontsize=8.5)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{extension}"), dpi=300 if extension == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    return gf, bf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark_root.resolve()
    results = root / "results" / "hallmark_head"
    figures = root / "figures" / "hallmark_head"
    figures.mkdir(parents=True, exist_ok=True)

    gsea_path = results / "conventional_hallmark_gsea.csv"
    bridge_path = results / "direct_hallmark_head_deltas.csv"
    gmat, bmat = build_matrices(gsea_path, bridge_path)
    order = fixed_order(gmat)
    gmat, bmat = gmat.loc[order], bmat.loc[order]
    metrics = pd.concat([
        phase_metrics(gmat, "Conventional Hallmark GSEA"),
        phase_metrics(bmat, "Frozen Bridge Hallmark head"),
    ], ignore_index=True)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 15.2),
                             gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.17, right=.96, bottom=.115, top=.91, wspace=.20)
    draw_heatmap(axes[0], gmat, "Conventional Hallmark GSEA", "Normalized enrichment score (NES)",
                 metrics.query("method == 'Conventional Hallmark GSEA'"), True)
    draw_heatmap(axes[1], bmat, "Frozen Bridge Hallmark functional state",
                 "MTLE / kainate − matched control score",
                 metrics.query("method == 'Frozen Bridge Hallmark head'"), False)
    fig.suptitle("Human MTLE and mouse epilepsy: complete 50-Hallmark landscape",
                 fontsize=16, fontweight="bold")
    fig.text(.5, .025,
             "Rows use one phenotype-independent display order derived from correlation clustering of the four-column GSEA pattern. "
             "Color scales are centered at zero and are method-specific; magnitudes are not directly interchangeable.",
             ha="center", va="bottom", fontsize=8.5)

    outbase = figures / "gsea_vs_bridge_hallmark_heatmap"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{extension}"), dpi=300 if extension == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame({"row_order": range(1, 51), "hallmark": order,
                          "display_name": [clean_name(x) for x in order]})
    for prefix, matrix in (("gsea_nes", gmat), ("bridge_delta", bmat)):
        for col in COLS:
            table[f"{prefix}_{col.lower().replace(' ', '_')}"] = matrix[col].to_numpy()
    table.to_csv(results / "gsea_vs_bridge_hallmark_heatmap_values.csv", index=False)
    metrics.to_csv(results / "gsea_vs_bridge_hallmark_heatmap_metrics.csv", index=False)
    focus_gsea, focus_bridge = plot_focus(
        gmat, bmat, figures / "epilepsy_focused_gsea_vs_bridge_hallmark_heatmap")
    focus_table = pd.DataFrame({"display_order": range(1, len(focus_gsea) + 1),
                                "hallmark": focus_gsea.index})
    focus_table["biological_group"] = [
        group for group, terms in FOCUS_GROUPS.items() for _ in terms]
    for prefix, matrix in (("gsea_nes", focus_gsea), ("bridge_delta", focus_bridge)):
        for col in COLS:
            focus_table[f"{prefix}_{col.lower().replace(' ', '_')}"] = matrix[col].to_numpy()
    focus_table.to_csv(results / "epilepsy_focused_hallmark_heatmap_values.csv", index=False)
    provenance = {
        "analysis": "visualization_only",
        "inputs": [str(gsea_path), str(bridge_path)],
        "n_hallmarks": 50,
        "columns": COLS,
        "ordering": "Average-linkage hierarchical clustering using correlation distance on the saved 50x4 GSEA NES matrix; reused unchanged for Bridge.",
        "display": "Raw saved values; separate symmetric zero-centered scales per method; no row scaling.",
        "limitations": "The two panels use different biological quantities and numerical scales. Similar heatmap patterns are descriptive and do not replace the benchmark's permutation tests.",
    }
    (results / "gsea_vs_bridge_hallmark_heatmap_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")
    print(metrics.to_string(index=False))
    print(outbase)


if __name__ == "__main__":
    main()
