#!/usr/bin/env python3
"""Compact tables and figures for the MTLE pretraining-exposure extension."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import argparse,json
import matplotlib.pyplot as plt
import numpy as np,pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);a=p.parse_args();b=a.benchmark_root;r=b/'results/exposure_extension';f=b/'figures/exposure_extension';f.mkdir(parents=True,exist_ok=True)
 dirs=pd.read_csv(r/'study_level_disease_directions.csv');pairs=pd.read_csv(r/'exposure_pairwise_bridge_correspondence.csv');primary=pd.read_csv(b/'results/cross_species_direction_metrics.csv');de=pd.read_csv(r/'de_signature_cross_species.csv')
 # Auditable admitted sample counts; counts are samples, not independent studies.
 counts=pd.concat([
  pd.DataFrame([{'species':'human','study':'GSE256068','exposure_category':'study-unseen','samples':68,'valid_contrast':True},{'species':'mouse','study':'GSE319769','exposure_category':'study-unseen','samples':36,'valid_contrast':True}]),
  pd.read_csv(r/'GSE186334_input_manifest.csv').groupby('exposure_category').size().rename('samples').reset_index().assign(species='human',study='GSE186334'),
  pd.read_csv(r/'GSE99577_input_manifest.csv').groupby('exposure_category').size().rename('samples').reset_index().assign(species='mouse',study='GSE99577')],ignore_index=True)
 counts['valid_contrast']=np.where((counts.study=='GSE186334')&(counts.exposure_category=='study-seen / sample-unseen'),False,True);counts.to_csv(r/'exposure_cohort_summary.csv',index=False)
 # Strict method summary: values retain method-specific meaning and nulls.
 rows=[]
 for _,z in primary.iterrows():
  rows.append({'exposure':'study-unseen','method':z['method'],'mouse_phase':z.mouse_phase,'effect':z.observed_cosine,'effect_type':'disease-direction cosine','null_type':'phenotype-label','p_value':z.permutation_p_one_sided,'ci_low':z.bootstrap_ci_low,'ci_high':z.bootstrap_ci_high})
 for _,z in de.iterrows():
  rows.append({'exposure':'study-unseen','method':'Published-style DE','mouse_phase':z.mouse_phase,'effect':z.pearson,'effect_type':'ortholog DE log2FC Pearson','null_type':'gene-identity','p_value':z.gene_identity_permutation_p,'ci_low':z.bootstrap_ci_low,'ci_high':z.bootstrap_ci_high})
 pd.DataFrame(rows).to_csv(r/'matched_method_summary.csv',index=False)
 # Cohort schematic.
 fig,ax=plt.subplots(figsize=(9,4.5));q=counts.pivot_table(index=['species','study'],columns='exposure_category',values='samples',fill_value=0);q.plot.bar(stacked=True,ax=ax,color=['#d95f02','#7570b3','#1b9e77']);ax.set(ylabel='Eligible samples',xlabel='',title='Exposure-extension cohorts (study structure preserved)');ax.legend(title='Exposure',frameon=False);fig.tight_layout();fig.savefig(f/'exposure_cohort_design.png',dpi=300);fig.savefig(f/'exposure_cohort_design.pdf');plt.close(fig)
 # Human-direction x mouse-direction heatmap.
 selh=['human:GSE256068:study-unseen','human:GSE186334:exact-sample seen','human:meta:all-eligible'];q=pairs[pairs.human_direction.isin(selh)].copy();q['mouse_short']=q.mouse_direction.str.replace('mouse:','',regex=False).str.replace(':full eligible','',regex=False);mat=q.pivot(index='human_direction',columns='mouse_short',values='cosine').reindex(selh)
 fig,ax=plt.subplots(figsize=(max(12,.55*mat.shape[1]),4.2));im=ax.imshow(mat,cmap='coolwarm',vmin=-1,vmax=1,aspect='auto');ax.set(yticks=range(len(mat)),yticklabels=['Unseen GSE256068','Exact-seen GSE186334','Study-aware human meta'],xticks=range(mat.shape[1]),xticklabels=mat.columns, title='Frozen Bridge cross-species disease-direction correspondence');plt.setp(ax.get_xticklabels(),rotation=60,ha='right',fontsize=7);fig.colorbar(im,ax=ax,label='Cosine');fig.tight_layout();fig.savefig(f/'human_study_mouse_model_bridge_matrix.png',dpi=300);fig.savefig(f/'human_study_mouse_model_bridge_matrix.pdf');plt.close(fig)
 # Exposure views are descriptive because cells share vectors.
 fig,ax=plt.subplots(figsize=(9,5));z=pairs[(pairs.human_exposure!='mixed/full')&(pairs.mouse_exposure!='mixed/full')].copy();z['pair']=z.human_exposure+' ↔ '+z.mouse_exposure
 order=z.groupby('pair').cosine.median().sort_values().index
 for i,name in enumerate(order):
  y=z.loc[z.pair.eq(name),'cosine'];ax.scatter(np.full(len(y),i)+np.random.default_rng(42+i).normal(0,.04,len(y)),y,s=28,alpha=.75)
 ax.axhline(0,color='black',lw=.7);ax.set(xticks=range(len(order)),xticklabels=order,ylabel='Bridge disease-direction cosine',title='Exposure-stratified correspondence (descriptive; shared vectors)');plt.setp(ax.get_xticklabels(),rotation=25,ha='right');fig.tight_layout();fig.savefig(f/'seen_vs_unseen_bridge_correspondence.png',dpi=300);fig.savefig(f/'seen_vs_unseen_bridge_correspondence.pdf');plt.close(fig)
 # Strict methods: separate panels because cosine and DE Pearson are not interchangeable.
 summary=pd.DataFrame(rows);fig,axes=plt.subplots(1,2,figsize=(12,4.5))
 for method,g in summary[summary.effect_type.eq('disease-direction cosine')].groupby('method'):
  axes[0].plot(g.mouse_phase,g.effect,marker='o',label=method)
 axes[0].axhline(0,color='black',lw=.7);axes[0].set(title='Sample-level methods',ylabel='Direction cosine');axes[0].legend(frameon=False)
 g=summary[summary.method.eq('Published-style DE')];axes[1].plot(g.mouse_phase,g.effect,marker='o',color='#d95f02');axes[1].axhline(0,color='black',lw=.7);axes[1].set(title='Published-style gene signature',ylabel='DE log2FC Pearson');fig.tight_layout();fig.savefig(f/'bridge_raw_pca_de_comparison.png',dpi=300);fig.savefig(f/'bridge_raw_pca_de_comparison.pdf');plt.close(fig)
 ig_path=r/'ig_cross_species_summary.csv'
 if ig_path.exists():
  ig=pd.read_csv(ig_path);bridge=primary[primary.method.eq('Bridge')].set_index('mouse_phase');dez=de.set_index('mouse_phase');igz=ig.set_index('mouse_phase')
  nullplot=[]
  for phase in ['Acute','Intermediate','Chronic']:
   nullplot.extend([{'phase':phase,'analysis':'Bridge direction','null':'Phenotype label','p':bridge.loc[phase,'permutation_p_one_sided']},{'phase':phase,'analysis':'DE signature','null':'Gene identity','p':dez.loc[phase,'gene_identity_permutation_p']},{'phase':phase,'analysis':'Bridge IG','null':'Gene identity','p':igz.loc[phase,'pearson_gene_identity_p']}])
  nd=pd.DataFrame(nullplot);fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(3);width=.25
  for j,name in enumerate(['Bridge direction','DE signature','Bridge IG']):
   q=nd[nd.analysis.eq(name)].set_index('phase').loc[['Acute','Intermediate','Chronic']];ax.bar(x+(j-1)*width,-np.log10(q.p),width,label=f'{name} ({q.null.iloc[0]})')
  ax.axhline(-np.log10(.05),color='black',ls='--',lw=.8);ax.set(xticks=x,xticklabels=['Acute','Intermediate','Chronic'],ylabel='−log10 empirical p',title='Different nulls answer different questions');ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(f/'phenotype_vs_gene_identity_nulls.png',dpi=300);fig.savefig(f/'phenotype_vs_gene_identity_nulls.pdf');plt.close(fig)
 (r/'extension_figure_provenance.json').write_text(json.dumps({'seed':42,'warning':'exposure plot is descriptive because pairwise cells reuse disease vectors','method_panel_warning':'Bridge/raw/PCA cosine and DE Pearson are displayed on separate axes and not compared numerically'},indent=2)+'\n')
if __name__=='__main__':main()
