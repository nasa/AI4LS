#!/usr/bin/env python3
"""Cross-species conservation, DE controls, and pathways for cross-fitted IG."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
import statsmodels.api as sm
from scipy.stats import hypergeom,norm,pearsonr,rankdata,spearmanr

def cosine(a,b):return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
def bh(p):
 p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def gmt(path):
 d={}
 for line in path.read_text().splitlines():
  z=line.rstrip().split('\t');d[z[0]]=set(map(str.upper,z[2:]))
 return d
def fold_effects(work,species,contrast):
 a=np.load(work/f'{species}_crossfitted_fold_attributions.npy');m=pd.read_csv(work/f'{species}_crossfitted_fold_attribution_order.csv');q=m[m.contrast.eq(contrast)]
 rows=[]
 for fold,g in q.groupby('fold'):
  rows.append(a[g[g.role.eq('disease')].index[0]]-a[g[g.role.eq('control')].index[0]])
 return np.stack(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--gene-permutations',type=int,default=10000);p.add_argument('--bootstrap',type=int,default=5000);a=p.parse_args()
 b=a.benchmark_root;res=b/'results/exposure_extension';work=b/'work/exposure_extension/ig_full';fig=b/'figures/exposure_extension';fig.mkdir(parents=True,exist_ok=True)
 h=np.load(work/'human_crossfitted_ig.npz',allow_pickle=True);m=np.load(work/'mouse_crossfitted_ig.npz',allow_pickle=True);genes=h['genes'].astype(str);ha=h['Human']; phases=['Acute','Intermediate','Chronic']; rng=np.random.default_rng(a.seed)
 qc=pd.concat([pd.read_csv(res/'ig_qc_human.csv'),pd.read_csv(res/'ig_qc_mouse.csv')],ignore_index=True);qc.to_csv(res/'ig_qc.csv',index=False)
 de=pd.read_csv(res/'de_signature_matched_genes.csv');rows=[];summ=[];nulls=[];boots=[];reg=[]
 hf=fold_effects(work,'human','Human')
 for phase in phases:
  ma=m[phase];qde=de[de.phase.eq(phase)].drop_duplicates('human_gene').set_index('human_gene').reindex(genes)
  hde=qde.human_log2fc.to_numpy();mde=qde.mouse_log2fc.to_numpy();valid=np.isfinite(hde)&np.isfinite(mde)
  hr=np.argsort(np.argsort(-np.abs(ha)))+1;mr=np.argsort(np.argsort(-np.abs(ma)))+1
  for i,g in enumerate(genes):
   rows.append({'gene':g,'mouse_phase':phase,'human_ig':ha[i],'mouse_ig':ma[i],'human_abs_rank':hr[i],'mouse_abs_rank':mr[i],
    'human_de_log2fc':hde[i],'mouse_de_log2fc':mde[i],'signed_agreement':np.sign(ha[i])==np.sign(ma[i]),
    'conserved_ig_score':np.sign(ha[i]*ma[i])*np.sqrt(abs(ha[i]*ma[i]))})
  observed={'pearson':pearsonr(ha,ma).statistic,'spearman':spearmanr(ha,ma).statistic,'cosine':cosine(ha,ma)}
  mf=fold_effects(work,'mouse',phase)
  for rep in range(a.bootstrap):
   hb=hf[rng.integers(len(hf),size=len(hf))].mean(0);mb=mf[rng.integers(len(mf),size=len(mf))].mean(0)
   boots.append({'mouse_phase':phase,'bootstrap':rep,'pearson':pearsonr(hb,mb).statistic,'cosine':cosine(hb,mb)})
  for rep in range(a.gene_permutations):
   perm=rng.permutation(len(genes));nulls.append({'mouse_phase':phase,'permutation':rep,'null_type':'gene_identity','pearson':pearsonr(ha[perm],ma).statistic,'cosine':cosine(ha[perm],ma)})
  bn=pd.DataFrame([z for z in boots if z['mouse_phase']==phase]);nn=pd.DataFrame([z for z in nulls if z['mouse_phase']==phase])
  top={}
  for k in [50,100,250,500]:
   both=(hr<=k)&(mr<=k);signed=both&(np.sign(ha)==np.sign(ma));top[f'top{k}_overlap']=int(both.sum());top[f'signed_top{k}_overlap']=int(signed.sum());top[f'top{k}_hypergeom_p']=hypergeom.sf(both.sum()-1,len(genes),k,k)
  summ.append({'mouse_phase':phase,**observed,'pearson_gene_identity_p':(1+(np.abs(nn.pearson)>=abs(observed['pearson'])).sum())/(len(nn)+1),'cosine_gene_identity_p':(1+(np.abs(nn.cosine)>=abs(observed['cosine'])).sum())/(len(nn)+1),'pearson_bootstrap_ci_low':bn.pearson.quantile(.025),'pearson_bootstrap_ci_high':bn.pearson.quantile(.975),'cosine_bootstrap_ci_low':bn.cosine.quantile(.025),'cosine_bootstrap_ci_high':bn.cosine.quantile(.975),'human_abs_ig_vs_abs_de_spearman':spearmanr(np.abs(ha[valid]),np.abs(hde[valid])).statistic,'mouse_abs_ig_vs_abs_de_spearman':spearmanr(np.abs(ma[valid]),np.abs(mde[valid])).statistic,'cross_species_de_pearson':pearsonr(hde[valid],mde[valid]).statistic,**top})
  # Standardized mouse IG ~ human IG + within-species absolute DE effects.
  X=np.column_stack([ha[valid],np.abs(hde[valid]),np.abs(mde[valid])]);X=(X-X.mean(0))/X.std(0);y=(ma[valid]-ma[valid].mean())/ma[valid].std();fit=sm.OLS(y,sm.add_constant(X)).fit()
  for j,name in enumerate(['human_ig','abs_human_de','abs_mouse_de'],1):reg.append({'mouse_phase':phase,'predictor':name,'coefficient':fit.params[j],'p_value':fit.pvalues[j],'r_squared':fit.rsquared,'genes':valid.sum()})
 genes_out=pd.DataFrame(rows);genes_out.to_csv(res/'ig_gene_attributions.csv',index=False);summary=pd.DataFrame(summ);summary.to_csv(res/'ig_cross_species_summary.csv',index=False);pd.DataFrame(nulls).to_csv(res/'ig_gene_identity_nulls.csv',index=False);pd.DataFrame(boots).to_csv(res/'ig_bootstrap_results.csv',index=False);pd.DataFrame(reg).to_csv(res/'ig_vs_de_regression.csv',index=False)
 # Signed and conserved pathway rank tests using the existing frozen libraries.
 root=b.parents[1]/'benchmarks/_support/cross_species_exercise_response/results/per_study_ranked_gsea';libs={'GO':gmt(root/'GO_Biological_Process_2026.gmt'),'KEGG':gmt(root/'KEGG_2026.gmt')};hp=b/'references/hallmark_gene_sets.json'
 if hp.exists():libs['Hallmark']={k:set(map(str.upper,v)) for k,v in _load_benchmark_json(hp).items()}
 pathways=[]
 for phase,q in genes_out.groupby('mouse_phase'):
  q=q.set_index(q.gene.str.upper())
  scores={'human_ig':q.human_ig,'mouse_ig':q.mouse_ig,'conserved_ig':q.conserved_ig_score}
  for analysis,score in scores.items():
   ranks=rankdata(score);N=len(score)
   for library,sets in libs.items():
    block=[]
    for term,members in sets.items():
     mask=q.index.isin(members);n=mask.sum()
     if n<5 or n>2000:continue
     u=ranks[mask].sum()-n*(n+1)/2;mu=n*(N-n)/2;sd=np.sqrt(n*(N-n)*(N+1)/12);z=(u-mu)/max(sd,1e-12)
     block.append({'mouse_phase':phase,'analysis':analysis,'library':library,'term':term,'genes_in_term':n,'mean_score':score[mask].mean(),'rank_z':z,'positive_p':norm.sf(z),'negative_p':norm.cdf(z)})
    qp=bh([r['positive_p'] for r in block]);qn=bh([r['negative_p'] for r in block])
    for r,x,y in zip(block,qp,qn):r['positive_q']=x;r['negative_q']=y
    pathways.extend(block)
 pathway_frame=pd.DataFrame(pathways);pathway_frame.to_csv(res/'ig_pathway_conservation.csv',index=False)
 # Publication-quality compact figures from frozen outputs.
 fig1,axes=plt.subplots(1,3,figsize=(14,4.3))
 for ax,phase in zip(axes,phases):
  q=genes_out[genes_out.mouse_phase.eq(phase)];ax.scatter(q.human_ig,q.mouse_ig,s=3,alpha=.18);r=summary.set_index('mouse_phase').loc[phase];ax.set(title=f'{phase}: r={r.pearson:.2f}',xlabel='Human cross-fitted IG',ylabel='Mouse cross-fitted IG')
 fig1.tight_layout();fig1.savefig(fig/'human_mouse_ig_scatter.png',dpi=300);fig1.savefig(fig/'human_mouse_ig_scatter.pdf');plt.close(fig1)
 fig2,axes=plt.subplots(1,3,figsize=(14,4.3))
 for ax,phase in zip(axes,phases):
  q=genes_out[genes_out.mouse_phase.eq(phase)].dropna(subset=['mouse_de_log2fc']);ax.scatter(q.mouse_de_log2fc,q.mouse_ig,s=3,alpha=.18);ax.set(title=phase,xlabel='Mouse DESeq2 log2FC',ylabel='Mouse cross-fitted IG')
 fig2.tight_layout();fig2.savefig(fig/'ig_vs_de.png',dpi=300);fig2.savefig(fig/'ig_vs_de.pdf');plt.close(fig2)
 fig3,axes=plt.subplots(1,3,figsize=(15,8))
 for ax,phase in zip(axes,phases):
  q=genes_out[genes_out.mouse_phase.eq(phase)].nlargest(20,'conserved_ig_score').sort_values('conserved_ig_score');ax.barh(q.gene,q.conserved_ig_score,color='#2a9d8f');ax.set(title=phase,xlabel='Signed conserved IG score')
 fig3.tight_layout();fig3.savefig(fig/'top_conserved_ig_genes.png',dpi=300);fig3.savefig(fig/'top_conserved_ig_genes.pdf');plt.close(fig3)
 top=pathway_frame[pathway_frame.analysis.eq('conserved_ig')].copy();top['best_q']=top[['positive_q','negative_q']].min(axis=1);top=top.sort_values('best_q').groupby('mouse_phase').head(12)
 fig4,axes=plt.subplots(1,3,figsize=(17,7))
 for ax,phase in zip(axes,phases):
  q=top[top.mouse_phase.eq(phase)].sort_values('rank_z');ax.barh(q.term.str.slice(0,48),q.rank_z,color=np.where(q.rank_z>=0,'#2a9d8f','#e76f51'));ax.set(title=phase,xlabel='Conserved-attribution pathway rank z')
 fig4.tight_layout();fig4.savefig(fig/'ig_pathway_conservation.png',dpi=300);fig4.savefig(fig/'ig_pathway_conservation.pdf');plt.close(fig4)
 (res/'ig_analysis_provenance.json').write_text(json.dumps({'steps':8,'baseline':'zero natural log1p(TPM)','cross_fitting':'5-fold human, 6-fold per mouse phase; held-out condition centroids','gene_identity_permutations':a.gene_permutations,'biological_fold_bootstraps':a.bootstrap,'pathway_universe':15165,'interpretation':'model attribution, not causality'},indent=2)+'\n');print(summary.to_string(index=False))
if __name__=='__main__':main()
