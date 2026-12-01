#!/usr/bin/env python3
"""Plot complete 50-Hallmark Bridge-head versus GSEA agreement from saved results."""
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

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd


PHASES = ["Acute", "Intermediate", "Chronic"]
COLORS = {
    "Both supported": "#4b7f52",
    "Bridge only": "#4d67a8",
    "GSEA only": "#d18a32",
    "Neither": "#cfcfcf",
}
# Fixed before inspecting this plot: major epilepsy injury, inflammatory,
# metabolic, and growth-signaling programs discussed in the benchmark.
CORE_LABELS = {
    "Inflammatory Response",
    "Unfolded Protein Response", "Oxidative Phosphorylation",
    "Pperoxisome", "mTORC1 Signaling", "KRAS Signaling Dn",
}


def display(name: str) -> str:
    return {
        "TNF-alpha Signaling via NF-kB": "TNFα/NF-κB",
        "Inflammatory Response": "Inflammatory response",
        "Unfolded Protein Response": "Unfolded protein response",
        "Oxidative Phosphorylation": "Oxidative phosphorylation",
        "Pperoxisome": "Peroxisome",
        "mTORC1 Signaling": "mTORC1",
        "KRAS Signaling Up": "KRAS UP",
        "KRAS Signaling Dn": "KRAS DN",
        "Interferon Gamma Response": "Interferon-γ",
        "Interferon Alpha Response": "Interferon-α",
        "Fatty Acid Metabolism": "Fatty-acid metabolism",
        "IL-6/JAK/STAT3 Signaling": "IL-6/JAK/STAT3",
        "PI3K/AKT/mTOR  Signaling": "PI3K/AKT/mTOR",
        "TGF-beta Signaling": "TGF-β",
    }.get(name, name)


def build_table(root: Path) -> pd.DataFrame:
    rdir = root / "results/hallmark_head"
    bridge = pd.read_csv(rdir / "strict_individual_hallmarks.csv")
    gsea = pd.read_csv(rdir / "conventional_hallmark_gsea.csv").query("species == 'mouse'")
    keep = bridge[["phase", "hallmark", "mouse_delta", "mouse_delta_ci_low",
                   "mouse_delta_ci_high"]].copy()
    keep["bridge_supported"] = ((keep.mouse_delta_ci_low > 0) |
                                 (keep.mouse_delta_ci_high < 0))
    assert not keep[["phase", "hallmark"]].duplicated().any()
    assert not gsea[["phase", "hallmark"]].duplicated().any()
    keyed = gsea.set_index(["phase", "hallmark"])[["nes", "fdr_q"]]
    keys = pd.MultiIndex.from_frame(keep[["phase", "hallmark"]])
    assert keys.isin(keyed.index).all()
    keep[["nes", "fdr_q"]] = keyed.loc[keys].to_numpy()
    keep["gsea_supported"] = keep.fdr_q < .05
    keep["evidence_category"] = np.select(
        [keep.bridge_supported & keep.gsea_supported,
         keep.bridge_supported & ~keep.gsea_supported,
         ~keep.bridge_supported & keep.gsea_supported],
        ["Both supported", "Bridge only", "GSEA only"], default="Neither")
    for phase in PHASES:
        take = keep.phase.eq(phase)
        for source, dest in [("mouse_delta", "bridge_phase_z"), ("nes", "gsea_phase_z")]:
            x = keep.loc[take, source]
            keep.loc[take, dest] = (x - x.mean()) / x.std(ddof=0)
    keep["absolute_method_disagreement"] = (keep.bridge_phase_z - keep.gsea_phase_z).abs()
    keep["combined_extremeness"] = np.sqrt(keep.bridge_phase_z**2 + keep.gsea_phase_z**2)

    # Label the same small, prespecified biological set in every panel. All 50
    # pathways remain plotted; automatic outlier labels are intentionally
    # avoided to keep the complete landscape readable.
    reasons = {h: {"prespecified_epilepsy_program"} for h in CORE_LABELS}
    label_set = CORE_LABELS
    keep["label"] = keep.hallmark.isin(label_set)
    keep["label_reason"] = keep.hallmark.map(lambda h: ";".join(sorted(reasons.get(h, []))))
    return keep.sort_values(["phase", "hallmark"]).reset_index(drop=True)


def spread_positions(y: np.ndarray, lo: float, hi: float, gap: float) -> np.ndarray:
    """Deterministically separate label y positions while retaining order."""
    if not len(y): return y
    order = np.argsort(y); z = np.clip(y[order].copy(), lo, hi)
    for i in range(1, len(z)): z[i] = max(z[i], z[i-1] + gap)
    if z[-1] > hi:
        z -= z[-1] - hi
        for i in range(len(z)-2, -1, -1): z[i] = min(z[i], z[i+1] - gap)
    if z[0] < lo: z += lo - z[0]
    out = np.empty_like(z); out[order] = z
    return out


def plot(table: pd.DataFrame, outbase: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), sharex=True, sharey=True)
    lim = 1.14 * max(table.bridge_phase_z.abs().max(), table.gsea_phase_z.abs().max())
    for ax, phase in zip(axes, PHASES):
        s = table.loc[table.phase == phase].copy()
        for cat in COLORS:
            t = s.loc[s.evidence_category == cat]
            ax.scatter(t.gsea_phase_z, t.bridge_phase_z, s=48, color=COLORS[cat],
                       edgecolor="white", linewidth=.65, alpha=.95, zorder=3)
        ax.axhline(0, color="#777", lw=.75); ax.axvline(0, color="#777", lw=.75)
        ax.plot([-lim, lim], [-lim, lim], ls="--", color="#999", lw=.9, zorder=1)
        lab = s.loc[s.label].copy()
        # Put labels on the less crowded outer side based on point x location.
        for side, choose, xtext, align in [
            ("left", lab.gsea_phase_z >= 0, -.96*lim, "left"),
            ("right", lab.gsea_phase_z < 0, .96*lim, "right")]:
            t = lab.loc[choose].copy()
            ypos = spread_positions(t.bridge_phase_z.to_numpy(), -.90*lim, .90*lim,
                                     gap=.115*lim)
            for (_, r), yt in zip(t.iterrows(), ypos):
                ann = ax.annotate(display(r.hallmark), (r.gsea_phase_z, r.bridge_phase_z),
                                  xytext=(xtext, yt), textcoords="data", ha=align, va="center",
                                  fontsize=6.6, color="#222",
                                  arrowprops=dict(arrowstyle="-", color="#777", lw=.55,
                                                  shrinkA=1, shrinkB=3), zorder=4)
                ann.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(phase, fontsize=14, fontweight="bold")
        ax.set_xlabel("GSEA effect (within-phase z-score)")
        ax.grid(color="#e9e9e9", lw=.65, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Bridge-head effect (within-phase z-score)")
    fig.suptitle("Complete 50-Hallmark Bridge–GSEA pathway agreement", fontsize=17,
                 fontweight="bold", y=.985)
    handles = [Line2D([0],[0], marker="o", linestyle="none", color=COLORS[c],
                      markersize=7, label=c) for c in COLORS]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(.5, .025))
    fig.text(.5, -.005,
             "All 50 Hallmarks are shown; only six prespecified epilepsy-relevant programs are labeled consistently. Standardization is within method and phase.",
             ha="center", fontsize=8.3)
    fig.subplots_adjust(left=.06, right=.985, top=.89, bottom=.15, wspace=.12)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(outbase.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--benchmark-root",type=Path,required=True); args=ap.parse_args()
    root=args.benchmark_root.resolve()
    outdir=root/"results/hallmark_head/comparison_options"; figdir=root/"figures/hallmark_head/comparison_options"
    outdir.mkdir(parents=True,exist_ok=True); figdir.mkdir(parents=True,exist_ok=True)
    table=build_table(root)
    table.to_csv(outdir/"complete_50_hallmark_bridge_gsea_agreement.csv",index=False)
    plot(table,figdir/"complete_50_hallmark_bridge_gsea_agreement")
    prov={
        "analysis":"visualization_only_from_saved_results",
        "n_hallmarks":50,
        "standardization":"z-score separately across the 50 pathways within each method and phase",
        "fixed_label_rule":{
            "prespecified_core":sorted(CORE_LABELS),
            "automatic":"none",
            "same_six_labels_in_all_panels":True,
        },
        "support_rules":{"Bridge":"mouse biological-sample bootstrap 95% interval excludes zero",
                         "GSEA":"FDR q<0.05"},
        "limitations":["z-scores compare relative pathway landscapes, not raw Bridge and NES magnitudes",
                       "method-specific support criteria are not calibrated equivalents"]}
    (outdir/"complete_50_hallmark_bridge_gsea_agreement_provenance.json").write_text(json.dumps(prov,indent=2)+"\n")


if __name__=="__main__": main()
