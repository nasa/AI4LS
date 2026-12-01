#!/usr/bin/env python3
"""Figures and compact summaries for the frozen Hallmark-head validation."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import argparse, json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PHASES=["Acute","Intermediate","Chronic"]
KEY=["Inflammatory Response","TNF-alpha Signaling via NF-kB","Interferon Alpha Response",
     "Interferon Gamma Response","IL-6/JAK/STAT3 Signaling","Complement","Protein Secretion"]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True);a=ap.parse_args()
    b=a.benchmark_root;r=b/"results/hallmark_head";f=b/"figures/hallmark_head";f.mkdir(parents=True,exist_ok=True)
    glob=pd.read_csv(r/"strict_hallmark_correspondence.csv");terms=pd.read_csv(r/"strict_individual_hallmarks.csv")
    comp=pd.read_csv(r/"frozen_evidence_comparison.csv");gsea=pd.read_csv(r/"conventional_hallmark_gsea_correspondence.csv")
    # Full 50-dimensional change scatter.
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),sharex=True,sharey=True)
    colors={"conserved":"#2a9d8f","discordant":"#e76f51","unresolved":"#9aa0a6"}
    for ax,phase in zip(axs,PHASES):
        q=terms[terms.phase==phase]
        for cat,d in q.groupby("classification"):
            ax.scatter(d.human_delta,d.mouse_delta,s=32,color=colors[cat],label=cat,alpha=.85)
        ax.axhline(0,color=".75",lw=.8);ax.axvline(0,color=".75",lw=.8)
        co=glob[(glob.phase==phase)&(glob.statistic=="cosine")].iloc[0]
        ax.set_title(f"{phase}\ncos={co.observed:.3f}, permutation p={co.permutation_p_one_sided:.3f}")
        ax.set_xlabel("Human MTLE − control head change")
    axs[0].set_ylabel("Mouse kainate − control head change");axs[0].legend(frameon=False)
    fig.tight_layout();fig.savefig(f/"hallmark_head_human_mouse_changes.png",dpi=220);fig.savefig(f/"hallmark_head_human_mouse_changes.pdf");plt.close(fig)
    # Observed versus its own null.
    null=pd.read_csv(r/"strict_hallmark_permutations.csv.gz")
    fig,axs=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for ax,phase in zip(axs,PHASES):
        q=null[(null.phase==phase)&(null.statistic=="cosine")];obs=glob[(glob.phase==phase)&(glob.statistic=="cosine")].observed.iloc[0]
        sns.histplot(q.value,bins=45,stat="density",color="#8da0cb",ax=ax);ax.axvline(obs,color="#d73027",lw=2)
        ax.set(title=phase,xlabel="50-D cosine under label permutation")
    fig.tight_layout();fig.savefig(f/"hallmark_head_cosine_nulls.png",dpi=220);fig.savefig(f/"hallmark_head_cosine_nulls.pdf");plt.close(fig)
    # Prespecified relevant programs, all methods shown rather than selected by head result.
    q=comp[comp.hallmark.isin(KEY)].copy()
    enc={"conserved":1,"concordant":1,"discordant":-1,"divergent":-1,"unresolved":0,"no evidence":0,"no joint FDR evidence":0,"not available":np.nan}
    mats=[]
    for phase in PHASES:
        z=q[q.phase==phase].set_index("hallmark").reindex(KEY)
        mats.append(pd.DataFrame({f"Head {phase}":z.head_classification.map(enc),f"GSEA {phase}":z.gsea_classification.map(enc),
                                  f"Contextual {phase}":z.contextual_l12_classification.map(enc),f"IG {phase}":z.ig_classification.map(enc)}))
    mat=pd.concat(mats,axis=1)
    fig,ax=plt.subplots(figsize=(16,5));sns.heatmap(mat,cmap=sns.color_palette(["#d73027","#eeeeee","#1a9850"],as_cmap=True),vmin=-1,vmax=1,
        linewidths=.5,linecolor="white",cbar_kws={"ticks":[-1,0,1],"label":"discordant / no evidence / conserved"},ax=ax)
    ax.set(xlabel="Frozen analysis and mouse phase",ylabel="Prespecified Hallmark program")
    fig.tight_layout();fig.savefig(f/"hallmark_head_frozen_evidence_comparison.png",dpi=220);fig.savefig(f/"hallmark_head_frozen_evidence_comparison.pdf");plt.close(fig)
    # Compact summaries.
    rows=[]
    for phase in PHASES:
        q=terms[terms.phase==phase]
        row={"phase":phase,**{f"head_{k}":int((q.classification==k).sum()) for k in ["conserved","discordant","unresolved"]}}
        row.update({f"gsea_{k}":int(gsea.loc[gsea.phase==phase,k].iloc[0]) for k in ["both_fdr_significant_same_direction","both_fdr_significant_opposite_direction"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(r/"hallmark_validation_summary.csv",index=False)
    key=q=None
    comp[comp.hallmark.isin(KEY)].to_csv(r/"prespecified_program_comparison.csv",index=False)
    print(pd.read_csv(r/"hallmark_validation_summary.csv").to_string(index=False))
if __name__=="__main__":main()
