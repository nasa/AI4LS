#!/usr/bin/env python3
"""Plot the largest acute-referenced temporal Hallmark changes per method.

Each method independently selects the six largest absolute Intermediate-Acute
and Chronic-Acute changes. This avoids using Bridge to choose GSEA pathways or
vice versa. The script reads saved results only.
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


def clean(name: str) -> str:
    return {
        "Pperoxisome": "Peroxisome",
        "Myc Targets V1": "MYC targets V1",
        "Myc Targets V2": "MYC targets V2",
        "KRAS Signaling Dn": "KRAS signaling DN",
        "UV Response Up": "UV-response UP",
        "Unfolded Protein Response": "Unfolded protein response",
        "Interferon Alpha Response": "Interferon-alpha response",
        "Cholesterol Homeostasis": "Cholesterol homeostasis",
        "Pancreas Beta Cells": "Pancreas beta-cell signature",
        "mTORC1 Signaling": "mTORC1 signaling",
    }.get(name, name)


def prepare(matrix: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    matrix = matrix.loc[:, ["Acute", "Intermediate", "Chronic"]].copy()
    matrix["Intermediate_minus_Acute"] = matrix.Intermediate - matrix.Acute
    matrix["Chronic_minus_Acute"] = matrix.Chronic - matrix.Acute
    chosen = set(matrix.Intermediate_minus_Acute.abs().nlargest(top_n).index)
    chosen |= set(matrix.Chronic_minus_Acute.abs().nlargest(top_n).index)
    out = matrix.loc[list(chosen)].copy()
    out["max_abs_change"] = out[["Intermediate_minus_Acute", "Chronic_minus_Acute"]].abs().max(axis=1)
    out = out.sort_values("max_abs_change", ascending=True)
    out.insert(0, "hallmark", out.index)
    out.insert(0, "display_order", range(1, len(out) + 1))
    return out.reset_index(drop=True)


def draw(table: pd.DataFrame, method: str, unit: str, outbase: Path):
    y = np.arange(len(table))
    i = table.Intermediate_minus_Acute.to_numpy()
    c = table.Chronic_minus_Acute.to_numpy()
    limit = 1.15 * max(abs(i).max(), abs(c).max())
    fig, ax = plt.subplots(figsize=(10.8, max(5.6, .54 * len(table) + 2.3)))
    fig.subplots_adjust(left=.31, right=.94, bottom=.17, top=.80)
    ax.axvline(0, color="#303030", lw=1.2, zorder=0)
    for yi, a, b in zip(y, i, c):
        ax.plot([a, b], [yi, yi], color="#c7c7c7", lw=2, zorder=1)
    ax.scatter(i, y, s=78, color="#df8f2d", edgecolor="white", linewidth=.8,
               label="Intermediate − Acute", zorder=3)
    ax.scatter(c, y, s=78, color="#65539b", edgecolor="white", linewidth=.8,
               marker="D", label="Chronic − Acute", zorder=3)
    for yi, val in zip(y, i):
        ax.annotate(f"{val:+.2f}", (val, yi), xytext=(5 if val >= 0 else -5, 7),
                    textcoords="offset points", ha="left" if val >= 0 else "right", fontsize=7.5)
    for yi, val in zip(y, c):
        ax.annotate(f"{val:+.2f}", (val, yi), xytext=(5 if val >= 0 else -5, -11),
                    textcoords="offset points", ha="left" if val >= 0 else "right", fontsize=7.5)
    ax.set_yticks(y, [clean(x) for x in table.hallmark])
    ax.set_xlim(-limit, limit)
    ax.set_xlabel(f"Change relative to Acute ({unit})\n← lower than Acute     higher than Acute →")
    ax.set_title(f"{method}: largest pathway-state changes after the acute phase",
                 fontsize=14, fontweight="bold", pad=52)
    ax.grid(axis="x", color="#e5e5e5", linewidth=.7)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(.5, .035,
             "Pathways are selected independently for this method as the union of the six largest absolute "
             "Intermediate−Acute and Chronic−Acute changes. Values are descriptive differences of saved scores.",
             ha="center", fontsize=8.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def combined_table(ht: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    hi = ht.set_index("hallmark")
    gi = gt.set_index("hallmark")
    shared = set(hi.index) & set(gi.index)
    bridge_only = set(hi.index) - shared
    gsea_only = set(gi.index) - shared

    def method_rank(frame):
        return frame.max_abs_change.rank(pct=True)

    hr, gr = method_rank(hi), method_rank(gi)
    shared_order = sorted(shared, key=lambda x: max(hr[x], gr[x]), reverse=True)
    bridge_order = sorted(bridge_only, key=lambda x: hi.loc[x, "max_abs_change"], reverse=True)
    gsea_order = sorted(gsea_only, key=lambda x: gi.loc[x, "max_abs_change"], reverse=True)
    order = shared_order + bridge_order + gsea_order
    rows = []
    for term in order:
        rows.append({
            "hallmark": term,
            "selection_group": "selected by both" if term in shared else (
                "Bridge-selected" if term in bridge_only else "GSEA-selected"),
            "bridge_acute": float(hi.loc[term, "Acute"]) if term in hi.index else np.nan,
            "bridge_intermediate_minus_acute": float(
                hi.loc[term, "Intermediate_minus_Acute"] if term in hi.index else np.nan),
            "bridge_chronic_minus_acute": float(
                hi.loc[term, "Chronic_minus_Acute"] if term in hi.index else np.nan),
            "gsea_acute": float(gi.loc[term, "Acute"]) if term in gi.index else np.nan,
            "gsea_intermediate_minus_acute": float(
                gi.loc[term, "Intermediate_minus_Acute"] if term in gi.index else np.nan),
            "gsea_chronic_minus_acute": float(
                gi.loc[term, "Chronic_minus_Acute"] if term in gi.index else np.nan),
        })
    # Populate the non-selecting method from the complete matrices later in main.
    out = pd.DataFrame(rows)
    out.insert(0, "display_order", range(1, len(out) + 1))
    return out


def draw_combined(table: pd.DataFrame, outbase: Path):
    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(16.8, max(7.2, .48 * len(table) + 2.8)), sharey=True)
    fig.subplots_adjust(left=.22, right=.97, bottom=.14, top=.80, wspace=.10)
    specs = [
        ("bridge", "Frozen Bridge Hallmark head", "Predicted Hallmark-score delta"),
        ("gsea", "Conventional Hallmark GSEA", "NES"),
    ]
    group_colors = {
        "selected by both": "#eef2f6",
        "Bridge-selected": "#f3ecf8",
        "GSEA-selected": "#fff2df",
    }
    for ax, (prefix, title, unit) in zip(axes, specs):
        i = table[f"{prefix}_intermediate_minus_acute"].to_numpy()
        c = table[f"{prefix}_chronic_minus_acute"].to_numpy()
        limit = 1.15 * np.nanmax(np.abs(np.r_[i, c]))
        for yi, group in enumerate(table.selection_group):
            ax.axhspan(yi - .48, yi + .48, color=group_colors[group], zorder=0)
        ax.axvline(0, color="#303030", lw=1.2, zorder=1)
        for yi, a, b in zip(y, i, c):
            ax.plot([a, b], [yi, yi], color="#bcbcbc", lw=1.8, zorder=2)
        ax.scatter(i, y, s=62, color="#df8f2d", edgecolor="white", linewidth=.7,
                   label="Intermediate − Acute", zorder=3)
        ax.scatter(c, y, s=62, color="#65539b", edgecolor="white", linewidth=.7,
                   marker="D", label="Chronic − Acute", zorder=3)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel(f"Change relative to Acute ({unit})\n← lower     higher →")
        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=48)
        ax.grid(axis="x", color="#dedede", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2,
                  fontsize=8.5)
    axes[0].set_yticks(y, [clean(x) for x in table.hallmark], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Largest pathway-state changes after Acute: Bridge and GSEA",
                 fontsize=16, fontweight="bold", y=.965)
    from matplotlib.patches import Patch
    legend = [Patch(facecolor=color, edgecolor="none", label=label)
              for label, color in group_colors.items()]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .055),
               frameon=False, ncol=3, fontsize=8.5)
    fig.text(.5, .022,
             "Shared rows use identical pathways and phase contrasts. Axes remain method-specific because Bridge deltas and GSEA NES are different quantities.",
             ha="center", fontsize=8.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def draw_combined_levels(table: pd.DataFrame, outbase: Path):
    """Show original disease-control effects for Acute, Intermediate, Chronic."""
    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 2, figsize=(16.8, max(7.2, .48 * len(table) + 2.8)), sharey=True)
    fig.subplots_adjust(left=.22, right=.97, bottom=.14, top=.80, wspace=.10)
    specs = [
        ("bridge", "Frozen Bridge Hallmark head", "Disease − matched-control score"),
        ("gsea", "Conventional Hallmark GSEA", "Normalized enrichment score (NES)"),
    ]
    phases = [
        ("acute", "Acute", "#b33b2e", "o"),
        ("intermediate", "Intermediate", "#df8f2d", "o"),
        ("chronic", "Chronic", "#65539b", "D"),
    ]
    group_colors = {
        "selected by both": "#eef2f6",
        "Bridge-selected": "#f3ecf8",
        "GSEA-selected": "#fff2df",
    }
    for ax, (prefix, title, unit) in zip(axes, specs):
        values = [table[f"{prefix}_{phase}"].to_numpy() for phase, *_ in phases]
        limit = 1.12 * np.nanmax(np.abs(np.concatenate(values)))
        for yi, group in enumerate(table.selection_group):
            ax.axhspan(yi - .48, yi + .48, color=group_colors[group], zorder=0)
        ax.axvline(0, color="#303030", lw=1.2, zorder=1)
        for yi, row_values in enumerate(zip(*values)):
            ax.plot(row_values, [yi] * 3, color="#bcbcbc", lw=1.7, zorder=2)
        offsets = [-.12, 0, .12]
        for offset, ((phase, label, color, marker), vals) in enumerate(zip(phases, values)):
            ax.scatter(vals, y + offsets[offset], s=58, color=color, edgecolor="white",
                       linewidth=.7, marker=marker, label=label, zorder=3)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel(f"Mouse kainate − phase-matched control ({unit})\n← lower in epilepsy     higher in epilepsy →")
        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=48)
        ax.grid(axis="x", color="#dedede", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3,
                  fontsize=8.5)
    axes[0].set_yticks(y, [clean(x) for x in table.hallmark], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Mouse epilepsy pathway states across Acute, Intermediate, and Chronic phases",
                 fontsize=16, fontweight="bold", y=.965)
    from matplotlib.patches import Patch
    legend = [Patch(facecolor=color, edgecolor="none", label=label)
              for label, color in group_colors.items()]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .055),
               frameon=False, ncol=3, fontsize=8.5)
    fig.text(.5, .022,
             "Points are original disease-versus-phase-matched-control effects, not changes from Acute. "
             "Rows are the union of pathways with the largest temporal changes in either method; numerical axes remain method-specific.",
             ha="center", fontsize=8.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.benchmark_root.resolve()
    results = root / "results" / "hallmark_head"
    figures = root / "figures" / "hallmark_head"
    figures.mkdir(parents=True, exist_ok=True)

    head_long = pd.read_csv(results / "direct_hallmark_head_deltas.csv")
    head = head_long.pivot(index="hallmark", columns="phase", values="mouse_delta")
    gsea_long = pd.read_csv(results / "conventional_hallmark_gsea.csv").query("species == 'mouse'")
    gsea = gsea_long.pivot(index="hallmark", columns="phase", values="nes")
    assert head.shape == (50, 3) and gsea.shape == (50, 3)
    ht, gt = prepare(head), prepare(gsea)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    draw(ht, "Frozen Bridge Hallmark head", "predicted Hallmark-score delta",
         figures / "bridge_top_temporal_hallmark_changes")
    draw(gt, "Conventional Hallmark GSEA", "NES",
         figures / "gsea_top_temporal_hallmark_changes")
    ht.to_csv(results / "bridge_top_temporal_hallmark_changes.csv", index=False)
    gt.to_csv(results / "gsea_top_temporal_hallmark_changes.csv", index=False)
    ct = combined_table(ht, gt)
    # Fill every selected pathway for both methods, including pathways selected only by the other method.
    for prefix, matrix in (("bridge", head), ("gsea", gsea)):
        indexed = matrix.loc[ct.hallmark]
        ct[f"{prefix}_acute"] = indexed.Acute.to_numpy()
        ct[f"{prefix}_intermediate"] = indexed.Intermediate.to_numpy()
        ct[f"{prefix}_chronic"] = indexed.Chronic.to_numpy()
        ct[f"{prefix}_intermediate_minus_acute"] = (indexed.Intermediate - indexed.Acute).to_numpy()
        ct[f"{prefix}_chronic_minus_acute"] = (indexed.Chronic - indexed.Acute).to_numpy()
    draw_combined(ct, figures / "bridge_gsea_top_temporal_hallmark_changes")
    draw_combined_levels(ct, figures / "bridge_gsea_three_phase_hallmark_states")
    ct.to_csv(results / "bridge_gsea_top_temporal_hallmark_changes.csv", index=False)
    provenance = {
        "analysis": "visualization_only_from_saved_results",
        "selection_per_method": "union of six largest absolute Intermediate-Acute and six largest absolute Chronic-Acute changes",
        "bridge_input": str(results / "direct_hallmark_head_deltas.csv"),
        "gsea_input": str(results / "conventional_hallmark_gsea.csv"),
        "combined_plot": "union of independently selected Bridge and GSEA pathways; identical rows with method-specific numerical axes",
        "interpretation": "Each plot is independently selected within method; changes are descriptive effect-size differences, not formal between-phase tests.",
    }
    (results / "top_temporal_hallmark_changes_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print("Bridge\n", ht.to_string(index=False))
    print("\nGSEA\n", gt.to_string(index=False))


if __name__ == "__main__":
    main()
