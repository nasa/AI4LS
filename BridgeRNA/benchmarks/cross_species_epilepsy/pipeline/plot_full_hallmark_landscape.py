#!/usr/bin/env python3
"""Publication figures for the saved 50-Hallmark MTLE landscapes.

No inference or statistical test is performed here. Classifications and q-values
are read from the frozen result tables. Labels are selected deterministically:
up to four strongest FDR-supported points in each direction (ordered by q then
effect-product magnitude), followed by the largest effect-product points until
eight labels are shown. This prevents pathway-name selection based on biological
expectations while ensuring that conserved and discordant findings can both be
seen.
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

PHASES = ["Acute", "Intermediate", "Chronic"]
COLORS = {"conserved": "#17855b", "discordant": "#c7473d", "unresolved": "#8a9199"}
MARKERS = {"conserved": "o", "discordant": "D", "unresolved": "o"}


def select_labels(d: pd.DataFrame, qcol: str, effectcol: str, max_per_direction=4, max_total=8):
    chosen=[]
    for category in ["conserved", "discordant"]:
        supported=d[d.category.eq(category)].sort_values([qcol,effectcol],ascending=[True,False])
        chosen.extend(supported.head(max_per_direction).index.tolist())
    for idx in d.sort_values(effectcol, ascending=False).index:
        if idx not in chosen: chosen.append(idx)
        if len(chosen) >= max_total: break
    return chosen


def annotate_repel(ax, d, indices, xcol, ycol, lim):
    """Deterministic two-sided vertical label placement with leader lines."""
    span = 2 * lim
    items = d.loc[indices]
    for right in [False, True]:
        q = items[(items[xcol] >= 0) if right else (items[xcol] < 0)].sort_values(ycol)
        if q.empty: continue
        raw = ((q[ycol].to_numpy() + lim) / span).clip(.04, .96)
        gap = .105 if len(q) <= 5 else .085
        pos = raw.copy()
        for i in range(1, len(pos)): pos[i] = max(pos[i], pos[i-1] + gap)
        if pos[-1] > .96: pos -= pos[-1] - .96
        for i in range(len(pos)-2, -1, -1): pos[i] = min(pos[i], pos[i+1] - gap)
        if pos[0] < .04: pos += .04 - pos[0]
        tx = .69 if right else .31
        for (_, row), ty in zip(q.iterrows(), pos):
            label = textwrap.fill(str(row.hallmark), width=24)
            ax.annotate(label, xy=(row[xcol], row[ycol]), xycoords="data",
                        xytext=(tx, ty), textcoords="axes fraction",
                        ha="left" if right else "right", va="center", fontsize=7.2,
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=.55,
                                        shrinkA=2, shrinkB=3, connectionstyle="arc3,rad=0.08"),
                        bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=.78),
                        zorder=5)


def draw_panel(ax, d, xcol, ycol, lim, title, show_legend=False):
    ax.axhspan(0, lim, xmin=.5, xmax=1, color="#17855b", alpha=.035, zorder=0)
    ax.axhspan(-lim, 0, xmin=0, xmax=.5, color="#17855b", alpha=.035, zorder=0)
    ax.axhspan(0, lim, xmin=0, xmax=.5, color="#c7473d", alpha=.035, zorder=0)
    ax.axhspan(-lim, 0, xmin=.5, xmax=1, color="#c7473d", alpha=.035, zorder=0)
    for category in ["unresolved", "conserved", "discordant"]:
        q=d[d.category.eq(category)]
        if q.empty: continue
        supported=category != "unresolved"
        ax.scatter(q[xcol],q[ycol],s=52 if supported else 38,marker=MARKERS[category],
                   facecolors=COLORS[category] if supported else "none",
                   edgecolors=COLORS[category],linewidths=1.15,alpha=.95,
                   label={"conserved":"FDR conserved","discordant":"FDR discordant",
                          "unresolved":"Unresolved/descriptive"}[category],zorder=3)
    ax.axhline(0,color="#4d4d4d",lw=.75,zorder=1);ax.axvline(0,color="#4d4d4d",lw=.75,zorder=1)
    ax.plot([-lim,lim],[-lim,lim],ls=":",lw=.65,color="#999999",zorder=1)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",title=title)
    ax.grid(True,color="#e8e8e8",lw=.5,zorder=0)
    if show_legend: ax.legend(loc="lower right",fontsize=7.5,frameon=True,framealpha=.94)


def head_frames(path):
    h=pd.read_csv(path).copy()
    h["category"]=h.classification
    h["support_q"]=np.where(h.category.eq("conserved"),h.conserved_q,
                     np.where(h.category.eq("discordant"),h.discordant_q,np.minimum(h.conserved_q,h.discordant_q)))
    h["effect_magnitude"]=h["product"].abs()
    return h


def gsea_frames(path):
    g=pd.read_csv(path); human=g.query("species=='human'").set_index("hallmark")
    rows=[]
    for phase in PHASES:
        mouse=g.query("species=='mouse' and phase==@phase").set_index("hallmark")
        for term in sorted(set(human.index)&set(mouse.index)):
            x,y=human.loc[term],mouse.loc[term]
            joint=max(float(x.fdr_q),float(y.fdr_q)); same=np.sign(x.nes)==np.sign(y.nes)
            cat="conserved" if joint<.05 and same else ("discordant" if joint<.05 else "unresolved")
            rows.append(dict(phase=phase,hallmark=term,human_nes=float(x.nes),mouse_nes=float(y.nes),
                             human_q=float(x.fdr_q),mouse_q=float(y.fdr_q),support_q=joint,
                             effect_product=float(x.nes*y.nes),effect_magnitude=abs(float(x.nes*y.nes)),category=cat))
    return pd.DataFrame(rows)


def plot_landscape(data, xcol, ycol, xlabel, ylabel, outbase, method_title, label_rows):
    lim=1.08*max(abs(data[xcol]).max(),abs(data[ycol]).max())
    fig,axs=plt.subplots(1,3,figsize=(18,6.15),sharex=True,sharey=True,constrained_layout=True)
    for j,(ax,phase) in enumerate(zip(axs,PHASES)):
        d=data[data.phase.eq(phase)].copy()
        labels=select_labels(d,"support_q","effect_magnitude")
        for idx in labels:
            row=d.loc[idx];label_rows.append(dict(method=method_title,phase=phase,hallmark=row.hallmark,
                category=row.category,support_q=row.support_q,effect_magnitude=row.effect_magnitude,label_rule="up to 4 per FDR direction, then absolute cross-species product; maximum 8"))
        draw_panel(ax,d,xcol,ycol,lim,phase,show_legend=(j==2));annotate_repel(ax,d,labels,xcol,ycol,lim)
        ax.set_xlabel(xlabel)
    axs[0].set_ylabel(ylabel)
    fig.suptitle(f"{method_title}: complete 50-Hallmark cross-species landscape",fontsize=15,fontweight="bold")
    for ext in ["png","pdf","svg"]: fig.savefig(outbase.with_suffix("."+ext),dpi=300 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)
    return lim


def combined(head,gsea,outbase,label_rows):
    hlim=1.08*max(abs(head.human_delta).max(),abs(head.mouse_delta).max())
    glim=1.08*max(abs(gsea.human_nes).max(),abs(gsea.mouse_nes).max())
    fig,axs=plt.subplots(2,3,figsize=(18,11.3),constrained_layout=True)
    for row,(data,xcol,ycol,lim,name) in enumerate([(head,"human_delta","mouse_delta",hlim,"Bridge Hallmark head"),(gsea,"human_nes","mouse_nes",glim,"Conventional GSEA")]):
        for col,phase in enumerate(PHASES):
            ax=axs[row,col];d=data[data.phase.eq(phase)].copy();labels=select_labels(d,"support_q","effect_magnitude")
            draw_panel(ax,d,xcol,ycol,lim,phase if row==0 else "",show_legend=(col==2))
            annotate_repel(ax,d,labels,xcol,ycol,lim)
            ax.set_xlabel("Human pathway delta" if row==0 else "Human NES")
            if col==0: ax.set_ylabel(f"{name}\n"+("Mouse pathway delta" if row==0 else "Mouse NES"))
    for col,phase in enumerate(PHASES): axs[0,col].set_title(phase,fontsize=12,fontweight="bold")
    fig.suptitle("Complete 50-Hallmark human–mouse landscape across frozen methods",fontsize=16,fontweight="bold")
    for ext in ["png","pdf","svg"]: fig.savefig(outbase.with_suffix("."+ext),dpi=300 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True);a=ap.parse_args()
    r=a.benchmark_root/"results/hallmark_head";out=a.benchmark_root/"figures/hallmark_head";out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","pdf.fonttype":42,"ps.fonttype":42})
    head=head_frames(r/"strict_individual_hallmarks.csv");gsea=gsea_frames(r/"conventional_hallmark_gsea.csv")
    labels=[]
    plot_landscape(head,"human_delta","mouse_delta","Human MTLE − control pathway delta","Mouse kainate − control pathway delta",
                   out/"full_bridge_hallmark_head_landscape","Bridge Hallmark head",labels)
    plot_landscape(gsea,"human_nes","mouse_nes","Human MTLE vs control NES","Mouse kainate vs control NES",
                   out/"full_conventional_gsea_hallmark_landscape","Conventional Hallmark GSEA",labels)
    combined(head,gsea,out/"full_bridge_vs_gsea_hallmark_landscape",labels)
    pd.DataFrame(labels).drop_duplicates(["method","phase","hallmark"]).to_csv(r/"full_landscape_auto_labels.csv",index=False)
    print(pd.DataFrame(labels).drop_duplicates(["method","phase","hallmark"]).groupby(["method","phase"]).hallmark.apply(lambda x:"; ".join(x)).to_string())

if __name__=="__main__":main()
