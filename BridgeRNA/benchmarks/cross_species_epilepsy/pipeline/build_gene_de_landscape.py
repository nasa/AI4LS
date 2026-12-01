#!/usr/bin/env python3
"""Gene-level DE landscape and DE-versus-IG comparison from saved results."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse, json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

from plot_full_hallmark_landscape import PHASES, draw_panel, gsea_frames
from plot_gsea_vs_ig_hallmark_landscape import annotate_repel_fixed, ig_frames

COLORS={"conserved":"#17855b","discordant":"#c7473d","unresolved":"#8a9199"}

def metrics(x,y):
    nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y));d=x-y
    return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
        cosine=float(np.dot(x,y)/max(nx*ny,1e-12)),same_sign=float(np.mean(np.sign(x)==np.sign(y))),
        normalized_distance=float(np.linalg.norm(d)/max(nx+ny,1e-12)),human_norm=nx,mouse_norm=ny)

def build_table(root):
    r=root/'results/exposure_extension';matched=pd.read_csv(r/'de_signature_matched_genes.csv')
    effects=pd.read_csv(r/'de_signature_gene_effects.csv');human=effects.query("species=='human' and phase=='all'").rename(columns={c:'human_'+c for c in ['pvalue','padj','baseMean']})
    mouse=effects.query("species=='mouse'").rename(columns={c:'mouse_'+c for c in ['pvalue','padj','baseMean']})
    h=human[['gene','human_pvalue','human_padj','human_baseMean']].rename(columns={'gene':'human_gene'})
    m=mouse[['gene','phase','mouse_pvalue','mouse_padj','mouse_baseMean']].rename(columns={'gene':'mouse_gene'})
    out=matched.merge(h,on='human_gene',how='left',validate='many_to_one').merge(m,on=['mouse_gene','phase'],how='left',validate='one_to_one')
    out['de_same_sign']=np.sign(out.human_log2fc)==np.sign(out.mouse_log2fc)
    out['joint_de_q']=out[['human_padj','mouse_padj']].max(axis=1)
    out['de_category']=np.where((out.joint_de_q<.05)&out.de_same_sign,'conserved',np.where((out.joint_de_q<.05)&~out.de_same_sign,'discordant','unresolved'))
    ig=pd.read_csv(r/'ig_gene_attributions.csv')
    keep=['gene','mouse_phase','human_ig','mouse_ig','human_abs_rank','mouse_abs_rank','signed_agreement','conserved_ig_score']
    out=out.merge(ig[keep],left_on=['human_gene','phase'],right_on=['gene','mouse_phase'],how='left',validate='one_to_one').drop(columns=['gene','mouse_phase'])
    out['ig_same_sign']=np.sign(out.human_ig)==np.sign(out.mouse_ig)
    out.to_csv(root/'results/hallmark_head/gene_de_ortholog_landscape.csv',index=False)
    return out

def summarize(root,d):
    prior=pd.read_csv(root/'results/exposure_extension/de_signature_cross_species.csv').set_index('mouse_phase')
    rows=[]
    for p in PHASES:
        q=d[d.phase==p].dropna(subset=['human_log2fc','mouse_log2fc']);z=metrics(q.human_log2fc.to_numpy(),q.mouse_log2fc.to_numpy())
        assert abs(z['pearson']-prior.loc[p,'pearson'])<1e-12
        rows.append(dict(phase=p,genes=len(q),**z,pearson_gene_bootstrap_ci_low=prior.loc[p,'bootstrap_ci_low'],
            pearson_gene_bootstrap_ci_high=prior.loc[p,'bootstrap_ci_high'],gene_identity_permutation_p=prior.loc[p,'gene_identity_permutation_p'],
            biological_sample_bootstrap_available=False))
    pd.DataFrame(rows).to_csv(root/'results/hallmark_head/gene_de_concordance_metrics.csv',index=False)
    # Explicit sensitivity definitions for strongly discordant IG genes.
    assoc=[]
    for p in PHASES:
        q=d[d.phase==p].dropna(subset=['human_ig','mouse_ig']).copy();q['de_discordant']=~q.de_same_sign
        for k in [50,100,250,500]:
            strong=(q.human_abs_rank<=k)&(q.mouse_abs_rank<=k)&(~q.ig_same_sign)
            a=int((strong&q.de_discordant).sum());b=int((strong&~q.de_discordant).sum());c=int((~strong&q.de_discordant).sum());e=int((~strong&~q.de_discordant).sum())
            odds,pv=fisher_exact([[a,b],[c,e]])
            assoc.append(dict(phase=p,top_k=k,matched_genes=len(q),strongly_discordant_ig_genes=int(strong.sum()),strong_ig_with_de_discordance=a,
                strong_ig_with_de_concordance=b,strong_ig_de_discordance_fraction=a/max(a+b,1),background_de_discordance_fraction=c/max(c+e,1),fisher_odds_ratio=odds,fisher_p=pv,
                de_product_vs_ig_product_spearman=spearmanr(q.human_log2fc*q.mouse_log2fc,q.human_ig*q.mouse_ig).statistic))
    a=pd.DataFrame(assoc);a['fisher_q']=multipletests(a.fisher_p,method='fdr_bh')[1];a.to_csv(root/'results/hallmark_head/ig_discordant_gene_de_association.csv',index=False)
    return pd.DataFrame(rows),a

def head_frame(root):
    h=pd.read_csv(root/'results/hallmark_head/direct_hallmark_head_deltas.csv')
    p=pd.read_csv(root/'results/hallmark_head/strict_individual_hallmarks.csv')
    h=h.merge(p[['phase','hallmark','classification','conserved_q','discordant_q']],on=['phase','hallmark'],validate='one_to_one');h['category']=h.classification
    return h

def draw_gene_panel(ax,q,lim,title,legend=False):
    ax.axhspan(0,lim,xmin=.5,xmax=1,color=COLORS['conserved'],alpha=.035);ax.axhspan(-lim,0,xmin=0,xmax=.5,color=COLORS['conserved'],alpha=.035)
    ax.axhspan(0,lim,xmin=0,xmax=.5,color=COLORS['discordant'],alpha=.035);ax.axhspan(-lim,0,xmin=.5,xmax=1,color=COLORS['discordant'],alpha=.035)
    for cat,size,alpha in [('unresolved',7,.16),('conserved',10,.55),('discordant',11,.65)]:
        z=q[q.de_category==cat];ax.scatter(z.human_log2fc,z.mouse_log2fc,s=size,c=COLORS[cat],marker='o' if cat!='discordant' else 'D',alpha=alpha,
            edgecolors='none',label={'unresolved':'Unresolved','conserved':'FDR conserved','discordant':'FDR discordant'}[cat],rasterized=True)
    ax.axhline(0,color='#4d4d4d',lw=.75);ax.axvline(0,color='#4d4d4d',lw=.75);ax.plot([-lim,lim],[-lim,lim],':',lw=.65,color='#999')
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',title=title);ax.grid(True,color='#e8e8e8',lw=.5)
    if legend:ax.legend(loc='lower right',fontsize=7.5,frameon=True,markerscale=2)
    # Existing-statistics-driven labels: jointly FDR-significant genes with the
    # largest absolute cross-species effect products, maximum six per panel.
    sig=q[q.de_category!='unresolved'].copy();sig['effect']=(sig.human_log2fc*sig.mouse_log2fc).abs();idx=sig.sort_values(['joint_de_q','effect'],ascending=[True,False]).head(6).index
    z=q.copy();z['hallmark']=z.human_gene;annotate_repel_fixed(ax,z,idx.tolist(),'human_log2fc','mouse_log2fc',lim)

def figures(root,d):
    out=root/'figures/hallmark_head';fixed=pd.read_csv(root/'results/hallmark_head/gsea_vs_ig_fixed_label_set.csv').hallmark.tolist()
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'ps.fonttype':42})
    lim=1.05*max(abs(d.human_log2fc).max(),abs(d.mouse_log2fc).max())
    fig,axs=plt.subplots(1,3,figsize=(18,6.15),constrained_layout=True)
    for j,p in enumerate(PHASES):draw_gene_panel(axs[j],d[d.phase==p],lim,p,legend=j==2);axs[j].set_xlabel('Human MTLE vs control DESeq2 log2FC')
    axs[0].set_ylabel('Mouse kainate vs control DESeq2 log2FC');fig.suptitle('One-to-one ortholog differential-expression concordance',fontsize=15,fontweight='bold')
    for ext in ['png','pdf','svg']:fig.savefig((out/'gene_de_log2fc_landscape').with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)
    # 4x3 synthesis in requested order.
    g=gsea_frames(root/'results/hallmark_head/conventional_hallmark_gsea.csv');h=head_frame(root);i=ig_frames(root/'results/exposure_extension/ig_pathway_conservation.csv')
    specs=[('DE',d,'human_log2fc','mouse_log2fc','Human DESeq2 log2FC','Mouse DESeq2 log2FC'),('GSEA',g,'human_nes','mouse_nes','Human NES','Mouse NES'),
      ('Bridge Hallmark-50 Δ',h,'human_delta','mouse_delta','Human functional-state Δ','Mouse functional-state Δ'),('Bridge IG',i,'human_ig_rank_z','mouse_ig_rank_z','Human pathway rank z','Mouse pathway rank z')]
    fig,axs=plt.subplots(4,3,figsize=(18,21.2),constrained_layout=True)
    for row,(name,z,x,y,xlab,ylab) in enumerate(specs):
        rowlim=lim if name=='DE' else 1.08*max(abs(z[x]).max(),abs(z[y]).max())
        for col,p in enumerate(PHASES):
            q=z[z.phase==p]
            if name=='DE':draw_gene_panel(axs[row,col],q,rowlim,p if row==0 else '',legend=col==2)
            else:
                labels=q.index[q.hallmark.isin(fixed)].tolist();draw_panel(axs[row,col],q,x,y,rowlim,p if row==0 else '',show_legend=col==2);annotate_repel_fixed(axs[row,col],q,labels,x,y,rowlim)
            axs[row,col].set_xlabel(xlab)
            if col==0:axs[row,col].set_ylabel(name+'\n'+ylab)
    fig.suptitle('Cross-species MTLE landscape from gene expression to Bridge attribution',fontsize=16,fontweight='bold')
    for ext in ['png','pdf','svg']:fig.savefig((out/'de_gsea_hallmark_head_ig_4x3_landscape').with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark-root',type=Path,required=True);a=ap.parse_args();root=a.benchmark_root
    d=build_table(root);metrics_df,assoc=summarize(root,d);figures(root,d)
    (root/'results/hallmark_head/gene_de_landscape_provenance.json').write_text(json.dumps({'inputs':['results/exposure_extension/de_signature_gene_effects.csv','results/exposure_extension/de_signature_matched_genes.csv','results/exposure_extension/ig_gene_attributions.csv'],
      'de_method':'existing strict-cohort DESeq2 log2FC; no DE refit','orthologs':'existing one-to-one mapping and contrast-specific DESeq2 filters','uncertainty':'existing 10000-gene bootstrap Pearson CI and gene-identity permutation retained; biological-sample bootstrap unavailable from aggregate saved DE results and not fabricated',
      'strong_ig_discordance':'opposite IG signs and both species absolute IG rank <= k; k=50,100,250,500','plot':'all genes retained; identical linear limits across phases; no clipping','upstream_rerun':False},indent=2)+'\n')
    print(metrics_df.to_string(index=False));print('\nTop-500 IG-discordance comparison\n',assoc[assoc.top_k==500].to_string(index=False))
if __name__=='__main__':main()
