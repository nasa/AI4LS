#!/usr/bin/env python3
"""Plot saved conventional GSEA and Bridge-IG Hallmark effects in one 2x3 figure.

This is visualization only. It reuses the exact style helpers and deterministic
label rule from ``plot_full_hallmark_landscape.py`` and reads existing q-values;
it performs no inference, enrichment, permutation, or other statistical test.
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
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_full_hallmark_landscape import PHASES, draw_panel, gsea_frames, select_labels


def annotate_repel_fixed(ax, d, indices, xcol, ycol, lim):
    """Dense deterministic label repulsion using two lanes on the crowded side.

    The label typography, boxes, and leader lines match the existing landscape;
    lanes only prevent the fixed 14-label set from overlapping when most human
    effects have the same sign.
    """
    span=2*lim;items=d.loc[indices]
    for right in [False,True]:
        q=items[(items[xcol]>=0) if right else (items[xcol]<0)].sort_values(ycol)
        if q.empty:continue
        if len(q)>7:
            # Give every label a unique vertical slot; alternating horizontal
            # lanes preserve readable leader lines without text collisions.
            positions=np.linspace(.055,.945,len(q))
            xslots=([.68,.98] if right else [.02,.32])
            aligns=["left","right"]
            scheduled=[(q.iloc[[i]],xslots[i%2],aligns[i%2],np.array([positions[i]])) for i in range(len(q))]
        else:
            scheduled=[(q,.69 if right else .31,"left" if right else "right",None)]
        for lane,tx,ha,pos in scheduled:
            raw=((lane[ycol].to_numpy()+lim)/span).clip(.045,.955)
            if pos is None:
                gap=min(.145,.90/max(len(lane)-1,1));pos=raw.copy()
                for i in range(1,len(pos)):pos[i]=max(pos[i],pos[i-1]+gap)
                if pos[-1]>.955:pos-=pos[-1]-.955
                for i in range(len(pos)-2,-1,-1):pos[i]=min(pos[i],pos[i+1]-gap)
                if pos[0]<.045:pos+=.045-pos[0]
            for (_,row),ty in zip(lane.iterrows(),pos):
                ax.annotate(textwrap.fill(str(row.hallmark),width=24),xy=(row[xcol],row[ycol]),xycoords="data",
                    xytext=(tx,ty),textcoords="axes fraction",ha=ha,va="center",fontsize=7.2,
                    arrowprops=dict(arrowstyle="-",color="#666666",lw=.55,shrinkA=2,shrinkB=3,connectionstyle="arc3,rad=0.08"),
                    bbox=dict(boxstyle="round,pad=.12",fc="white",ec="none",alpha=.78),zorder=5)


def ig_frames(path: Path) -> pd.DataFrame:
    d=pd.read_csv(path).query("library == 'Hallmark'")
    rows=[]
    for phase in PHASES:
        h=d[(d.mouse_phase.eq(phase)) & (d.analysis.eq("human_ig"))].set_index("term")
        m=d[(d.mouse_phase.eq(phase)) & (d.analysis.eq("mouse_ig"))].set_index("term")
        c=d[(d.mouse_phase.eq(phase)) & (d.analysis.eq("conserved_ig"))].set_index("term")
        assert len(h)==len(m)==len(c)==50 and set(h.index)==set(m.index)==set(c.index)
        for term in sorted(h.index):
            hr,mr,cr=h.loc[term],m.loc[term],c.loc[term]
            hq=min(float(hr.positive_q),float(hr.negative_q));mq=min(float(mr.positive_q),float(mr.negative_q))
            joint=max(hq,mq);product=float(hr.rank_z*mr.rank_z)
            category="conserved" if joint<.05 and product>0 else ("discordant" if joint<.05 and product<0 else "unresolved")
            rows.append(dict(phase=phase,hallmark=term,human_ig_rank_z=float(hr.rank_z),mouse_ig_rank_z=float(mr.rank_z),
                human_ig_q=hq,mouse_ig_q=mq,support_q=joint,effect_product=product,effect_magnitude=abs(product),category=category,
                conserved_ig_rank_z=float(cr.rank_z),conserved_ig_positive_q=float(cr.positive_q),conserved_ig_negative_q=float(cr.negative_q)))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True);a=ap.parse_args()
    r=a.benchmark_root/"results/hallmark_head";out=a.benchmark_root/"figures/hallmark_head";out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","pdf.fonttype":42,"ps.fonttype":42})
    gsea=gsea_frames(r/"conventional_hallmark_gsea.csv")
    ig=ig_frames(a.benchmark_root/"results/exposure_extension/ig_pathway_conservation.csv")
    # Freeze one common label set as the union of pathways selected by the
    # existing automatic rule in any method/phase panel.
    qualifying=[]
    for method,data in [("Conventional GSEA",gsea),("Bridge IG",ig)]:
        for phase in PHASES:
            q=data[data.phase.eq(phase)].copy()
            for idx in select_labels(q,"support_q","effect_magnitude"):
                qualifying.append(dict(method=method,phase=phase,hallmark=q.loc[idx,"hallmark"]))
    fixed_labels=sorted({x["hallmark"] for x in qualifying})
    glim=1.08*max(abs(gsea.human_nes).max(),abs(gsea.mouse_nes).max())
    ilim=1.08*max(abs(ig.human_ig_rank_z).max(),abs(ig.mouse_ig_rank_z).max())
    fig,axs=plt.subplots(2,3,figsize=(18,11.3),constrained_layout=True)
    label_rows=[]
    specifications=[(gsea,"human_nes","mouse_nes",glim,"Conventional GSEA","Human NES","Mouse NES"),
                    (ig,"human_ig_rank_z","mouse_ig_rank_z",ilim,"Bridge IG","Human IG pathway rank z","Mouse IG pathway rank z")]
    for row,(data,xcol,ycol,lim,method,xlabel,ylabel) in enumerate(specifications):
        for col,phase in enumerate(PHASES):
            ax=axs[row,col];q=data[data.phase.eq(phase)].copy();labels=q.index[q.hallmark.isin(fixed_labels)].tolist()
            draw_panel(ax,q,xcol,ycol,lim,phase if row==0 else "",show_legend=(col==2))
            annotate_repel_fixed(ax,q,labels,xcol,ycol,lim)
            ax.set_xlabel(xlabel)
            if col==0:ax.set_ylabel(f"{method}\n{ylabel}")
            for idx in labels:
                z=q.loc[idx];label_rows.append(dict(method=method,phase=phase,hallmark=z.hallmark,category=z.category,
                    support_q=z.support_q,effect_magnitude=z.effect_magnitude,
                    label_rule="fixed union of pathways qualifying under the original per-panel automatic-label rule"))
    for col,phase in enumerate(PHASES):axs[0,col].set_title(phase,fontsize=12,fontweight="bold")
    fig.suptitle("Cross-species Hallmark concordance: conventional GSEA versus Bridge IG",fontsize=16,fontweight="bold")
    base=out/"full_gsea_vs_bridge_ig_hallmark_landscape"
    for ext in ["png","pdf","svg"]:fig.savefig(base.with_suffix("."+ext),dpi=300 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(label_rows).to_csv(r/"gsea_vs_ig_auto_labels.csv",index=False)
    pd.DataFrame({"hallmark":fixed_labels}).to_csv(r/"gsea_vs_ig_fixed_label_set.csv",index=False)
    ig.to_csv(r/"bridge_ig_hallmark_scatter_values.csv",index=False)
    print(pd.DataFrame(label_rows).groupby(["method","phase"]).hallmark.apply(lambda x:"; ".join(x)).to_string())

if __name__=="__main__":main()
