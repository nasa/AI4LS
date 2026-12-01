#!/usr/bin/env python3
"""Build alternative Bridge-head versus GSEA views from saved MTLE results only."""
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


PHASES = ["Acute", "Intermediate", "Chronic"]
METHODS = ["Bridge", "GSEA"]
COLORS = {
    "Both supported": "#4b7f52",
    "Bridge only": "#4d67a8",
    "GSEA only": "#d18a32",
    "Neither": "#d2d2d2",
}
GROUP_SHORT = {
    "Seizure injury / inflammation": "Injury / inflammation",
    "Energy / redox metabolism": "Energy / redox",
    "Growth / injury signaling": "Growth / injury signaling",
}


def display(name: str) -> str:
    return {
        "TNF-alpha Signaling via NF-kB": "TNFα via NF-κB",
        "IL-6/JAK/STAT3 Signaling": "IL-6/JAK/STAT3",
        "Interferon Gamma Response": "Interferon-γ",
        "Interferon Alpha Response": "Interferon-α",
        "Reactive Oxygen Species Pathway": "Reactive oxygen species",
        "Unfolded Protein Response": "Unfolded protein response",
        "Oxidative Phosphorylation": "Oxidative phosphorylation",
        "Fatty Acid Metabolism": "Fatty-acid metabolism",
        "Pperoxisome": "Peroxisome",
        "Cholesterol Homeostasis": "Cholesterol homeostasis",
        "heme Metabolism": "Heme metabolism",
        "mTORC1 Signaling": "mTORC1",
        "PI3K/AKT/mTOR  Signaling": "PI3K/AKT/mTOR",
        "TGF-beta Signaling": "TGF-β",
        "KRAS Signaling Up": "KRAS UP",
        "KRAS Signaling Dn": "KRAS DN",
    }.get(name, name)


def load(root: Path) -> pd.DataFrame:
    p = root / "results/hallmark_head/epilepsy_energy_three_phase_hallmark_states.csv"
    d = pd.read_csv(p).sort_values("display_order").reset_index(drop=True)
    assert d.hallmark.is_unique and len(d) == 22
    return d


def long_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in d.iterrows():
        for phase in PHASES:
            key = phase.lower()
            bs, gs = bool(r[f"bridge_{key}_supported"]), bool(r[f"gsea_{key}_supported"])
            category = "Both supported" if bs and gs else (
                "Bridge only" if bs else ("GSEA only" if gs else "Neither"))
            rows.append({
                "biological_group": r.biological_group,
                "hallmark": r.hallmark,
                "phase": phase,
                "bridge_effect": r[f"bridge_{key}"],
                "bridge_supported": bs,
                "gsea_effect": r[f"gsea_{key}"],
                "gsea_supported": gs,
                "evidence_category": category,
                "bridge_phase_swing": r.bridge_phase_swing,
                "display_order": r.display_order,
            })
    out = pd.DataFrame(rows)
    # Within-phase standardization is for cross-method visualization only.
    for phase in PHASES:
        take = out.phase.eq(phase)
        for col in ["bridge_effect", "gsea_effect"]:
            x = out.loc[take, col]
            out.loc[take, col.replace("effect", "phase_z")] = (x - x.mean()) / x.std(ddof=0)
    return out


def savefig(fig, base: Path):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def evidence_matrix(d: pd.DataFrame, long: pd.DataFrame, figdir: Path):
    cats = list(COLORS)
    code = {c: i for i, c in enumerate(cats)}
    mat = np.array([[code[long.loc[(long.hallmark == h) & (long.phase == p),
                                   "evidence_category"].iloc[0]]
                     for p in PHASES] for h in d.hallmark])
    fig, ax = plt.subplots(figsize=(7.8, 10.2))
    fig.subplots_adjust(top=.84, bottom=.10)
    cmap = mpl.colors.ListedColormap([COLORS[c] for c in cats])
    ax.imshow(mat, cmap=cmap, vmin=-.5, vmax=len(cats)-.5, aspect="auto")
    ax.set_xticks(range(3), PHASES, fontweight="bold")
    ax.set_yticks(range(len(d)), [display(x) for x in d.hallmark], fontsize=8.5)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(d), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.25)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="y", length=0)
    bounds = np.cumsum(d.groupby("biological_group", sort=False).size().to_numpy())
    for b in bounds[:-1]: ax.axhline(b-.5, color="#222", lw=2)
    fig.suptitle("Which method resolves each pathway difference?", fontsize=14,
                 fontweight="bold", y=.975)
    ax.set_xlabel("Mouse epilepsy phase")
    fig.legend(handles=[Patch(color=COLORS[c], label=c) for c in cats], frameon=False,
               loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, fontsize=8.5)
    fig.text(.5, .01,
             "Bridge-only means its biological-sample bootstrap interval excludes zero while GSEA FDR q≥0.05; thresholds are method-specific and not equivalent tests.",
             ha="center", fontsize=7.8)
    savefig(fig, figdir / "option1_evidence_category_matrix")


def evidence_counts(long: pd.DataFrame, figdir: Path) -> pd.DataFrame:
    counts = (long.groupby(["phase", "evidence_category"]).size().rename("n_pathways")
              .reset_index())
    counts["fraction"] = counts.n_pathways / long.hallmark.nunique()
    counts["phase"] = pd.Categorical(counts.phase, PHASES, ordered=True)
    counts["evidence_category"] = pd.Categorical(counts.evidence_category, list(COLORS), ordered=True)
    counts = counts.sort_values(["phase", "evidence_category"])
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bottom = np.zeros(3)
    for cat in COLORS:
        vals = [int(counts.loc[(counts.phase == p) & (counts.evidence_category == cat),
                               "n_pathways"].sum()) for p in PHASES]
        bars = ax.bar(PHASES, vals, bottom=bottom, color=COLORS[cat], label=cat, width=.66)
        for rect, value, bot in zip(bars, vals, bottom):
            if value: ax.text(rect.get_x()+rect.get_width()/2, bot+value/2, str(value),
                              ha="center", va="center", fontsize=9, color="white" if cat != "Neither" else "#333")
        bottom += vals
    ax.set_ylim(0, long.hallmark.nunique())
    ax.set_ylabel("Number of focused Hallmark pathways")
    ax.set_title("Method-specific resolution across epilepsy phases", fontweight="bold")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .01, "Counts summarize the focused 22-pathway panel; they are not accuracy estimates.",
             ha="center", fontsize=8)
    savefig(fig, figdir / "option2_evidence_category_counts")
    return counts


def trajectory_small_multiples(d: pd.DataFrame, figdir: Path) -> pd.DataFrame:
    rows = []
    ncol = 4
    nrow = int(np.ceil(len(d) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.2, 14.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, (_, r) in zip(axes, d.iterrows()):
        for method, color, marker in [("bridge", "#3f63a8", "o"), ("gsea", "#d0802d", "s")]:
            vals = np.array([r[f"{method}_{p.lower()}"] for p in PHASES], float)
            denom = max(np.abs(vals).max(), 1e-12)
            scaled = vals / denom
            support = np.array([bool(r[f"{method}_{p.lower()}_supported"]) for p in PHASES])
            ax.plot(range(3), scaled, color=color, lw=1.5, alpha=.9)
            ax.scatter(np.arange(3)[support], scaled[support], color=color, marker=marker, s=30, zorder=3)
            ax.scatter(np.arange(3)[~support], scaled[~support], facecolor="white", edgecolor=color,
                       marker=marker, s=30, zorder=3)
            for p, raw, norm, sup in zip(PHASES, vals, scaled, support):
                rows.append(dict(hallmark=r.hallmark, biological_group=r.biological_group,
                                 phase=p, method=method.capitalize(), raw_effect=raw,
                                 normalized_effect=norm, supported=bool(sup)))
        ax.axhline(0, color="#777", lw=.7)
        ax.set_title(display(r.hallmark), fontsize=8.5)
        ax.set_xticks(range(3), ["A", "I", "C"], fontsize=7)
        ax.set_ylim(-1.15, 1.15)
        ax.grid(axis="y", color="#e6e6e6", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(d):]: ax.axis("off")
    fig.suptitle("Temporal shape of Bridge and GSEA pathway effects", fontsize=15, fontweight="bold", y=.995)
    fig.legend(handles=[Line2D([0],[0],color="#3f63a8",marker="o",label="Bridge"),
                        Line2D([0],[0],color="#d0802d",marker="s",label="GSEA")],
               frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5,.025))
    fig.text(.5, .008,
             "Within each pathway and method, values are divided by that trajectory's maximum absolute effect (shape only; A=Acute, I=Intermediate, C=Chronic).",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.98])
    savefig(fig, figdir / "option3_standardized_temporal_trajectories")
    return pd.DataFrame(rows)


def agreement_scatter(long: pd.DataFrame, figdir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), sharex=True, sharey=True)
    lim = 1.15 * max(long.bridge_phase_z.abs().max(), long.gsea_phase_z.abs().max())
    for ax, phase in zip(axes, PHASES):
        s = long.loc[long.phase == phase]
        for cat in COLORS:
            t = s.loc[s.evidence_category == cat]
            ax.scatter(t.gsea_phase_z, t.bridge_phase_z, s=47, color=COLORS[cat],
                       edgecolor="white", lw=.6, label=cat)
        discrepancy = (s.bridge_phase_z - s.gsea_phase_z).abs()
        for idx in discrepancy.nlargest(3).index:
            r = s.loc[idx]
            ax.annotate(display(r.hallmark), (r.gsea_phase_z, r.bridge_phase_z),
                        xytext=(4,4), textcoords="offset points", fontsize=7)
        ax.axhline(0,color="#888",lw=.7); ax.axvline(0,color="#888",lw=.7)
        ax.plot([-lim,lim],[-lim,lim],ls="--",color="#aaa",lw=.8)
        ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
        ax.set_title(phase, fontweight="bold")
        ax.set_xlabel("GSEA effect (phase z-score)")
        ax.grid(color="#ededed",lw=.6)
    axes[0].set_ylabel("Bridge effect (phase z-score)")
    fig.suptitle("Bridge–GSEA directional agreement within each phase", fontweight="bold", y=1.02)
    handles=[Line2D([0],[0],marker="o",linestyle="none",color=COLORS[c],label=c) for c in COLORS]
    fig.legend(handles=handles,frameon=False,ncol=4,loc="lower center",bbox_to_anchor=(.5,-.06))
    fig.text(.5,-.12,"Standardization is within method and phase; distances compare relative pathway patterns, not raw Bridge and NES scales.",ha="center",fontsize=8)
    savefig(fig, figdir / "option4_bridge_gsea_agreement_scatter")


def bridge_only(long: pd.DataFrame, figdir: Path) -> pd.DataFrame:
    s = long.query("evidence_category == 'Bridge only'").copy()
    s["label"] = s.phase.str[0] + " · " + s.hallmark.map(display)
    s["phase_order"] = s.phase.map({p:i for i,p in enumerate(PHASES)})
    s = s.sort_values(["phase_order", "bridge_effect"], ascending=[True,False]).reset_index(drop=True)
    y=np.arange(len(s))
    fig,axes=plt.subplots(1,2,figsize=(13.5,max(7.5,.34*len(s))),sharey=True)
    for ax,col,title,color in [(axes[0],"bridge_effect","Bridge head","#4d67a8"),
                               (axes[1],"gsea_effect","GSEA (unresolved)","#d18a32")]:
        ax.axvline(0,color="#333",lw=1)
        ax.hlines(y,0,s[col],color="#bbb",lw=1)
        ax.scatter(s[col],y,color=color,s=42,zorder=3)
        ax.set_title(title,fontweight="bold")
        ax.grid(axis="x",color="#e5e5e5")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    axes[0].set_yticks(y,s.label,fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Disease − control head score")
    axes[1].set_xlabel("NES")
    fig.suptitle("Pathway-phase differences resolved by Bridge but not GSEA",fontweight="bold")
    fig.text(.5,.01,"Selection rule: Bridge bootstrap interval excludes zero and GSEA FDR q≥0.05. Separate x-scales; this is not a magnitude comparison.",ha="center",fontsize=8)
    savefig(fig,figdir/"option5_bridge_only_resolved")
    return s.drop(columns=["label","phase_order"])


def coherence(long: pd.DataFrame, figdir: Path) -> pd.DataFrame:
    rows=[]
    for group in long.biological_group.drop_duplicates():
        for phase in PHASES:
            s=long.loc[(long.biological_group == group) & (long.phase == phase)]
            for method in ["bridge","gsea"]:
                eff=s[f"{method}_effect"].to_numpy()
                sup=s[f"{method}_supported"].to_numpy(bool)
                frac_pos=float((eff>0).mean())
                rows.append(dict(biological_group=group,phase=phase,method=method.capitalize(),
                                 n_pathways=len(s),fraction_positive=frac_pos,
                                 signed_direction_balance=2*frac_pos-1,
                                 dominant_sign_coherence=max(frac_pos,1-frac_pos),
                                 fraction_supported=float(sup.mean()),median_effect=float(np.median(eff))))
    out=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.9),sharey=True)
    cmap=mpl.colors.LinearSegmentedColormap.from_list("balance",["#315a9c","#f7f7f7","#b83b32"])
    groups=list(GROUP_SHORT)
    for ax,method in zip(axes,["Bridge","Gsea"]):
        s=out.loc[out.method == method]
        for yi,g in enumerate(groups):
            for xi,p in enumerate(PHASES):
                r=s.loc[(s.biological_group == g) & (s.phase == p)].iloc[0]
                ax.scatter(xi,yi,s=110+500*r.fraction_supported,c=[r.signed_direction_balance],
                           cmap=cmap,vmin=-1,vmax=1,edgecolor="#333",lw=.7)
                ax.text(xi,yi,f"{r.fraction_positive:.0%}",ha="center",va="center",fontsize=7)
        ax.set_xticks(range(3),PHASES)
        ax.set_title(method if method=="Bridge" else "GSEA",fontweight="bold")
        ax.set_xlim(-.6,2.6);ax.set_ylim(-.6,len(groups)-.4);ax.invert_yaxis()
        ax.grid(color="#ededed")
    axes[0].set_yticks(range(len(groups)),[GROUP_SHORT[g] for g in groups])
    fig.suptitle("Directional coherence within biological pathway blocks",fontweight="bold")
    fig.text(.5,.02,"Label = fraction of pathways positive; circle size = fraction supported. Redder = predominantly positive, bluer = predominantly negative.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.93])
    savefig(fig,figdir/"option6_biological_block_coherence")
    return out


def literature_table(long: pd.DataFrame) -> pd.DataFrame:
    # Prespecified synthesis of primary experimental observations discussed in
    # the benchmark; it is not used to select or score the plotted pathways.
    rows=[
        ("Acute cellular stress after status epilepticus","Acute","UPR; p53; apoptosis; ROS","Elevated acute stress/injury programs","Elevated; several FDR-supported","Broad agreement","https://pubmed.ncbi.nlm.nih.gov/28704930/"),
        ("Persistent neuroinflammatory response","All phases","TNF/NF-kB; interferons; IL-6/JAK/STAT3; inflammatory response","Positive across phases, generally strongest acute","Positive across phases","Broad agreement","https://pubmed.ncbi.nlm.nih.gov/42230582/"),
        ("Multiphasic mTOR activation","All phases","mTORC1; PI3K/AKT/mTOR","Positive all phases; mTORC1 largest intermediate","Positive all phases; later estimates mostly unresolved","Bridge more clearly resolves persistence","https://pubmed.ncbi.nlm.nih.gov/22761730/"),
        ("Dynamic lipid handling after kainate injury","Acute to chronic","Peroxisome; fatty-acid metabolism; cholesterol homeostasis","Coordinated phase-dependent changes","Mostly unresolved","Partial support; exact Bridge trajectory not directly validated","https://pubmed.ncbi.nlm.nih.gov/30767299/"),
        ("Acute mitochondrial/oxidative impairment","Acute","Oxidative phosphorylation; ROS","OXPHOS lower and ROS higher","OXPHOS positive unresolved; ROS positive unresolved","Bridge direction is more compatible with direct mitochondrial evidence","https://pubmed.ncbi.nlm.nih.gov/28704930/"),
        ("Iron/redox disturbance after seizures","Phase not directly matched","Heme metabolism","Intermediate-positive, chronic near zero","Positive unresolved","Indirect only; Hallmark heme state is not a direct iron assay","https://pubmed.ncbi.nlm.nih.gov/34224804/"),
    ]
    return pd.DataFrame(rows,columns=["literature_observation","relevant_phase","mapped_hallmarks","bridge_summary","gsea_summary","comparison","primary_source"])


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True);args=ap.parse_args()
    root=args.benchmark_root.resolve();res=root/"results/hallmark_head/comparison_options";fig=root/"figures/hallmark_head/comparison_options"
    res.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    d=load(root);long=long_table(d)
    long.to_csv(res/"focused_pathway_method_comparison.csv",index=False)
    evidence_matrix(d,long,fig)
    evidence_counts(long,fig).to_csv(res/"evidence_category_counts.csv",index=False)
    trajectory_small_multiples(d,fig).to_csv(res/"standardized_temporal_trajectories.csv",index=False)
    agreement_scatter(long,fig)
    bridge_only(long,fig).to_csv(res/"bridge_only_resolved_pathways.csv",index=False)
    coherence(long,fig).to_csv(res/"biological_block_coherence.csv",index=False)
    literature_table(long).to_csv(res/"literature_alignment.csv",index=False)
    provenance={
        "analysis":"visualization_and_descriptive_summaries_only_from_saved_results",
        "input":str(root/"results/hallmark_head/epilepsy_energy_three_phase_hallmark_states.csv"),
        "no_upstream_recomputation":True,
        "important_limitations":[
            "Bridge and GSEA support rules are different and should not be treated as calibrated equivalents.",
            "Within-phase z-scores and within-trajectory scaling are visual aids, not inferential statistics.",
            "The literature table records alignment of broad observations, not pathway-activity ground truth."
        ]}
    (res/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__": main()
