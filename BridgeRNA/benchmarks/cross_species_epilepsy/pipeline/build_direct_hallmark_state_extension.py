#!/usr/bin/env python3
"""Direct frozen Hallmark-head state analysis from existing MTLE predictions.

No model inference or upstream statistic is run. The script verifies that the
saved sample predictions reproduce the frozen deltas, performs biological-sample
bootstrap resampling, and combines existing GSEA/head/IG results for figures.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse, hashlib, json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from plot_full_hallmark_landscape import PHASES, draw_panel, gsea_frames
from plot_gsea_vs_ig_hallmark_landscape import annotate_repel_fixed, ig_frames

SEED=20260925

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def metrics(x,y):
    nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y));diff=x-y
    return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
        cosine=float(np.dot(x,y)/max(nx*ny,1e-12)),same_sign=float(np.mean(np.sign(x)==np.sign(y))),
        normalized_distance=float(np.linalg.norm(diff)/max(nx+ny,1e-12)),
        y_equals_x_rmse=float(np.sqrt(np.mean(diff**2)/2)),euclidean_distance=float(np.linalg.norm(diff)),
        human_norm=nx,mouse_norm=ny,human_mean_abs=float(np.mean(np.abs(x))),mouse_mean_abs=float(np.mean(np.abs(y))))

def delta(x,case):return x[case].mean(0)-x[~case].mean(0)

def load_scores(root):
    s=pd.read_parquet(root/'results/hallmark_head/strict_sample_hallmark_scores.parquet')
    order=pd.read_csv(root/'results/hallmark_head/strict_individual_hallmarks.csv').query("phase=='Acute'").hallmark.tolist()
    h=s.query("species=='human'").pivot(index=['sample_id','phenotype'],columns='hallmark',values='value').reset_index()
    human=(h[order].to_numpy(float),h.phenotype.eq('case').to_numpy(),h.sample_id.to_numpy())
    mouse={}
    for p in PHASES:
        q=s.query("species=='mouse' and phase==@p").pivot(index=['sample_id','phenotype'],columns='hallmark',values='value').reset_index()
        mouse[p]=(q[order].to_numpy(float),q.phenotype.eq('case').to_numpy(),q.sample_id.to_numpy())
    return order,human,mouse

def bootstrap_analysis(root,order,human,mouse,nboot,rng):
    hx,hc,_=human;hd=delta(hx,hc);observed={p:metrics(hd,delta(mouse[p][0],mouse[p][1])) for p in PHASES}
    metric_names=list(observed['Acute']);boots={p:{k:np.empty(nboot) for k in metric_names} for p in PHASES}
    h1,h0=np.flatnonzero(hc),np.flatnonzero(~hc)
    for r in range(nboot):
        dh=hx[rng.choice(h1,len(h1),replace=True)].mean(0)-hx[rng.choice(h0,len(h0),replace=True)].mean(0)
        for p in PHASES:
            mx,mc,_=mouse[p];m1,m0=np.flatnonzero(mc),np.flatnonzero(~mc)
            dm=mx[rng.choice(m1,len(m1),replace=True)].mean(0)-mx[rng.choice(m0,len(m0),replace=True)].mean(0)
            z=metrics(dh,dm)
            for k in metric_names:boots[p][k][r]=z[k]
    rows=[]
    for p in PHASES:
        for k,v in observed[p].items():
            lo,hi=np.quantile(boots[p][k],[.025,.975]);rows.append(dict(phase=p,metric=k,observed=v,bootstrap_ci_low=lo,bootstrap_ci_high=hi))
    pd.DataFrame(rows).to_csv(root/'results/hallmark_head/direct_head_temporal_metrics.csv',index=False)
    tests=[]
    for k in ['pearson','spearman','cosine','same_sign','normalized_distance','y_equals_x_rmse','mouse_norm','mouse_mean_abs']:
        similarity=k in ['pearson','spearman','cosine','same_sign'];vals={p:observed[p][k] for p in PHASES};bd=boots['Chronic'][k]-boots['Acute'][k]
        improve=(bd>0) if similarity else (bd<0)
        monotonic=((boots['Acute'][k]<boots['Intermediate'][k])&(boots['Intermediate'][k]<boots['Chronic'][k])) if similarity else ((boots['Acute'][k]>boots['Intermediate'][k])&(boots['Intermediate'][k]>boots['Chronic'][k]))
        intermediate_peak=(boots['Intermediate'][k]>boots['Acute'][k])&(boots['Intermediate'][k]>boots['Chronic'][k]) if similarity else (boots['Intermediate'][k]<boots['Acute'][k])&(boots['Intermediate'][k]<boots['Chronic'][k])
        tests.append(dict(metric=k,acute=vals['Acute'],intermediate=vals['Intermediate'],chronic=vals['Chronic'],chronic_minus_acute=vals['Chronic']-vals['Acute'],
            delta_ci_low=np.quantile(bd,.025),delta_ci_high=np.quantile(bd,.975),bootstrap_probability_chronic_improves=np.mean(improve),
            bootstrap_probability_monotonic_improvement=np.mean(monotonic),bootstrap_probability_intermediate_peak=np.mean(intermediate_peak)))
    pd.DataFrame(tests).to_csv(root/'results/hallmark_head/direct_head_temporal_tests.csv',index=False)
    # Probability that each phase is closest under each scale-free similarity.
    close=[]
    for k in ['pearson','spearman','cosine','same_sign']:
        mat=np.stack([boots[p][k] for p in PHASES],1);winner=np.argmax(mat,1)
        for j,p in enumerate(PHASES):close.append(dict(metric=k,phase=p,bootstrap_probability_closest=np.mean(winner==j)))
    pd.DataFrame(close).to_csv(root/'results/hallmark_head/direct_head_closest_phase_bootstrap.csv',index=False)
    # Exact delta table and invariant against the prior result.
    rows=[];prior=pd.read_csv(root/'results/hallmark_head/strict_individual_hallmarks.csv')
    for p in PHASES:
        md=delta(mouse[p][0],mouse[p][1])
        for j,t in enumerate(order):rows.append(dict(hallmark_order=j,hallmark=t,phase=p,human_delta=hd[j],mouse_delta=md[j]))
    deltas=pd.DataFrame(rows);chk=deltas.merge(prior[['phase','hallmark','human_delta','mouse_delta']],on=['phase','hallmark'],suffixes=('_new','_prior'),validate='one_to_one')
    assert np.allclose(chk.human_delta_new,chk.human_delta_prior,atol=1e-12) and np.allclose(chk.mouse_delta_new,chk.mouse_delta_prior,atol=1e-12)
    deltas.to_csv(root/'results/hallmark_head/direct_hallmark_head_deltas.csv',index=False)
    return deltas,observed,boots

def method_frames(root,deltas):
    g=gsea_frames(root/'results/hallmark_head/conventional_hallmark_gsea.csv')
    i=ig_frames(root/'results/exposure_extension/ig_pathway_conservation.csv')
    prior=pd.read_csv(root/'results/hallmark_head/strict_individual_hallmarks.csv')
    h=deltas.merge(prior[['phase','hallmark','classification','conserved_q','discordant_q']],on=['phase','hallmark'],validate='one_to_one')
    h['category']=h.classification;h['support_q']=np.where(h.category.eq('conserved'),h.conserved_q,np.where(h.category.eq('discordant'),h.discordant_q,np.minimum(h.conserved_q,h.discordant_q)))
    h['effect_magnitude']=(h.human_delta*h.mouse_delta).abs()
    return g,h,i

def comparison_table(root,g,h,i):
    rows=[]
    for p in PHASES:
        gg=g[g.phase==p].set_index('hallmark');hh=h[h.phase==p].set_index('hallmark');ii=i[i.phase==p].set_index('hallmark')
        for term in sorted(gg.index):
            gc,hc,ic=gg.loc[term].category,hh.loc[term].category,ii.loc[term].category
            if gc==hc==ic and gc!='unresolved':summary='all_three_agree_supported'
            elif hc=='conserved' and ic=='discordant':summary='head_conserved_ig_discordant'
            elif gc=='conserved' and hc=='conserved':summary='gsea_and_head_conserved'
            elif {gc,hc}=={'conserved','discordant'}:summary='gsea_head_opposite'
            else:summary='mixed_or_unresolved'
            rows.append(dict(phase=p,hallmark=term,gsea_category=gc,hallmark_head_category=hc,ig_category=ic,synthesis=summary,
                gsea_human_effect=gg.loc[term].human_nes,gsea_mouse_effect=gg.loc[term].mouse_nes,
                head_human_delta=hh.loc[term].human_delta,head_mouse_delta=hh.loc[term].mouse_delta,
                ig_human_rank_z=ii.loc[term].human_ig_rank_z,ig_mouse_rank_z=ii.loc[term].mouse_ig_rank_z,
                ig_conserved_product_rank_z=ii.loc[term].conserved_ig_rank_z,ig_conserved_product_q=ii.loc[term].conserved_ig_positive_q))
    out=pd.DataFrame(rows);out.to_csv(root/'results/hallmark_head/three_method_pathway_comparison.csv',index=False)
    summary=[]
    for method,d,x,y in [('GSEA',g,'human_nes','mouse_nes'),('Hallmark-head',h,'human_delta','mouse_delta'),('IG',i,'human_ig_rank_z','mouse_ig_rank_z')]:
        for p in PHASES:summary.append(dict(method=method,phase=p,**metrics(d[d.phase==p][x].to_numpy(),d[d.phase==p][y].to_numpy())))
    pd.DataFrame(summary).to_csv(root/'results/hallmark_head/three_method_temporal_summary.csv',index=False)
    return out

def figures(root,g,h,i,observed,boots):
    out=root/'figures/hallmark_head';out.mkdir(parents=True,exist_ok=True)
    fixed=pd.read_csv(root/'results/hallmark_head/gsea_vs_ig_fixed_label_set.csv').hallmark.tolist()
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'ps.fonttype':42})
    # Direct head landscape.
    lim=1.08*max(abs(h.human_delta).max(),abs(h.mouse_delta).max());fig,axs=plt.subplots(1,3,figsize=(18,6.15),constrained_layout=True)
    for col,p in enumerate(PHASES):
        q=h[h.phase==p];labels=q.index[q.hallmark.isin(fixed)].tolist();draw_panel(axs[col],q,'human_delta','mouse_delta',lim,p,show_legend=(col==2));annotate_repel_fixed(axs[col],q,labels,'human_delta','mouse_delta',lim)
        axs[col].set_xlabel('Human MTLE − control Hallmark-head Δ')
    axs[0].set_ylabel('Mouse kainate − control Hallmark-head Δ');fig.suptitle('Frozen Bridge Hallmark-50 functional-state concordance',fontsize=15,fontweight='bold')
    for ext in ['png','pdf','svg']:fig.savefig((out/'direct_hallmark_head_landscape').with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)
    # 3x3 three-method landscape.
    specs=[(g,'human_nes','mouse_nes','Conventional GSEA','Human NES','Mouse NES'),(h,'human_delta','mouse_delta','Bridge Hallmark-50 Δ','Human functional-state Δ','Mouse functional-state Δ'),(i,'human_ig_rank_z','mouse_ig_rank_z','Bridge IG','Human pathway rank z','Mouse pathway rank z')]
    fig,axs=plt.subplots(3,3,figsize=(18,16.2),constrained_layout=True)
    for row,(d,x,y,name,xlab,ylab) in enumerate(specs):
        lim=1.08*max(abs(d[x]).max(),abs(d[y]).max())
        for col,p in enumerate(PHASES):
            q=d[d.phase==p];labels=q.index[q.hallmark.isin(fixed)].tolist();draw_panel(axs[row,col],q,x,y,lim,p if row==0 else '',show_legend=(col==2));annotate_repel_fixed(axs[row,col],q,labels,x,y,lim);axs[row,col].set_xlabel(xlab)
            if col==0:axs[row,col].set_ylabel(name+'\n'+ylab)
    for col,p in enumerate(PHASES):axs[0,col].set_title(p,fontsize=12,fontweight='bold')
    fig.suptitle('Cross-species Hallmark landscape across expression, functional state, and attribution',fontsize=16,fontweight='bold')
    for ext in ['png','pdf','svg']:fig.savefig((out/'gsea_hallmark_head_ig_3x3_landscape').with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)
    # Direct-head temporal metric summary.
    panels=[('pearson','Pearson r'),('spearman','Spearman ρ'),('cosine','Cosine'),('same_sign','Same-sign pathways'),('normalized_distance','Normalized distance'),('mouse_norm','Mouse vector norm')]
    fig,axs=plt.subplots(2,3,figsize=(12.8,7.4),constrained_layout=True);x=np.arange(3)
    for ax,(k,title) in zip(axs.ravel(),panels):
        y=np.array([observed[p][k] for p in PHASES]);lo=np.array([np.quantile(boots[p][k],.025) for p in PHASES]);hi=np.array([np.quantile(boots[p][k],.975) for p in PHASES])
        ax.errorbar(x,y,yerr=[y-lo,hi-y],color='#3f6f8f',marker='o',ms=6,lw=1.8,capsize=3);ax.set_xticks(x,PHASES);ax.set_title(title,fontweight='bold');ax.grid(axis='y',color='#e5e5e5',lw=.6)
        if k in ['pearson','spearman','cosine']:ax.axhline(0,color='#777',lw=.7)
        if k=='same_sign':ax.set_ylim(0,1);ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    fig.suptitle('Frozen Hallmark-50 functional-state concordance across mouse phases',fontsize=15,fontweight='bold')
    for ext in ['png','pdf','svg']:fig.savefig((out/'direct_head_temporal_concordance').with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark-root',type=Path,required=True);ap.add_argument('--hallmark-root',type=Path,required=True);ap.add_argument('--bootstrap',type=int,default=10000);ap.add_argument('--seed',type=int,default=SEED);a=ap.parse_args()
    root=a.benchmark_root;hallmark_benchmark=a.hallmark_root/'benchmarks/hallmark_state_retrieval' if (a.hallmark_root/'benchmarks/hallmark_state_retrieval').exists() else a.hallmark_root
    frozen=hallmark_benchmark/'results/frozen';probe=frozen/'frozen_gtex_hallmark_probe.npz';orderp=frozen/'frozen_hallmark_order.csv';canon=frozen/'frozen_canonical_genes.csv'
    expected={'probe':'f3f6c2ddc75d872b1e78af189f9286ff2be64ee43e90047916fca5ffe0538931','order':'7975818ac52f21c9ed0ed50ef3406ba6512ab5715dc6673c6cc9fc39dfd3cc8d','canonical':'99b9353a8e393eb30ccf0b81e4dc7e8f61be8f260cac34b05c1ec064a293a527'}
    actual={'probe':sha256(probe),'order':sha256(orderp),'canonical':sha256(canon)};assert actual==expected
    order,human,mouse=load_scores(root);assert len(order)==50 and human[1].sum()==58 and (~human[1]).sum()==10
    for p in PHASES:assert mouse[p][1].sum()==6 and (~mouse[p][1]).sum()==6
    deltas,observed,boots=bootstrap_analysis(root,order,human,mouse,a.bootstrap,np.random.default_rng(a.seed));g,h,i=method_frames(root,deltas);comparison_table(root,g,h,i);figures(root,g,h,i,observed,boots)
    prov={'authoritative_read_only_root':str(a.hallmark_root),'authoritative_benchmark':str(hallmark_benchmark),'source_artifacts':{'probe':str(probe),'order':str(orderp),'canonical':str(canon)},'sha256':actual,
      'probe_contains':['weight[50,512]','bias[50]','mean[512]','scale[512]','hallmarks[50]','alpha=0.1'],'bridge_checkpoint_sha256':'f3491beaa697a0408dc1daeb6f8d648566bd46bafc6e44938d723e7ffc325541',
      'bridge_config_sha256':'1cccc2a0dc09da29f69b574e96f1fa2c5e70dc99d20a8b79d921d1e4fa49b805','preprocessing':'natural log1p(TPM); exact canonical 15165-gene order','pooling':'unweighted final-layer mean; normalize=false',
      'reuse':'existing cached MTLE embeddings and sample-level Hallmark predictions; no inference rerun','mouse_interpretation':'zero-shot cross-species predictions from a human GTEx-trained Hallmark head','bootstrap':a.bootstrap,'bootstrap_unit':'biological samples within each species/phase condition','seed':a.seed,
      'invariants':{'human_control':10,'human_mtle':58,'mouse_control_per_phase':6,'mouse_kainate_per_phase':6,'hallmarks':50,'saved_deltas_exactly_reproduced':True},'artifacts_copied':False}
    (root/'results/hallmark_head/direct_hallmark_state_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    print(pd.read_csv(root/'results/hallmark_head/direct_head_temporal_metrics.csv').pivot(index='metric',columns='phase',values='observed').to_string())
if __name__=='__main__':main()
