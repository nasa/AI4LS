#!/usr/bin/env python3
"""Study-balanced sensitivity of frozen Hallmark retrieval, without reranking.

Equal weight per linked GEO series component; representative selection uses
original rank only. Group identity is an operational metadata definition, not
proof of biological cohort independence.
"""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze_retrieved_hallmark_programs import style

BENCH=Path(__file__).resolve().parents[1]
ARCH=BENCH/'research_archive/tcga_archs4_state_retrieval'
AUDIT=BENCH/'results/four_cancer_hit_audit'
OUT=BENCH/'results/study_balanced_retrieval'
CASES=['BRCA','LUAD','HNSC','LGG']
GSE=re.compile(r'\bGSE\d+\b')


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def metrics(q,x):
 assert np.isfinite(q).all() and np.isfinite(x).all()
 return {'pearson':float(pearsonr(q,x).statistic),'spearman':float(spearmanr(q,x).statistic),
         'cosine':float(q@x/(np.linalg.norm(q)*np.linalg.norm(x)))}


def save(fig,stem):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=600)
 plt.close(fig)


def group_studies(hits,studies):
 parent={};edges=[]
 def find(x):
  parent.setdefault(x,x)
  if parent[x]!=x:parent[x]=find(parent[x])
  return parent[x]
 def union(a,b,kind,evidence):
  ra,rb=find(a),find(b)
  if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
  edges.append({'gse_a':a,'gse_b':b,'link_type':kind,'evidence':evidence})
 for h in hits.drop_duplicates('gsm').itertuples():
  ids=sorted(set(GSE.findall(h.series_id)))
  assert ids,h.gsm
  for g in ids:find(g)
  for g in ids[1:]:union(ids[0],g,'same GSM assigned to multiple GSEs',h.gsm)
 for r in studies.itertuples():
  find(r.gse)
  # Explicit parent/child links only. Affiliation and publication links do not merge cohorts.
  for g in re.findall(r'(?:SubSeries|SuperSeries) of:\s*(GSE\d+)',str(r.relations)):
   union(r.gse,g,'explicit GEO SubSeries/SuperSeries relation',str(r.relations))
 components={}
 for node in sorted(parent):components.setdefault(find(node),[]).append(node)
 groups={g:'SG_'+min(members,key=lambda x:int(x[3:])) for members in components.values() for g in members}
 mapping=pd.DataFrame([{'gse':g,'study_group_id':groups[g],'in_audited_hit_studies':g in set(studies.gse)} for g in sorted(groups)])
 group_members={groups[m[0]]:';'.join(m) for m in components.values()}
 mapping['component_gse_accessions']=mapping.study_group_id.map(group_members)
 ids=[]
 for h in hits.itertuples():
  assignment=set(groups[g] for g in GSE.findall(h.series_id));assert len(assignment)==1
  ids.append(assignment.pop())
 return ids,mapping,pd.DataFrame(edges)


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 print('Study-balance four frozen top-100 lists; no search, fitting, inference or downloads.',flush=True)
 plan={'cases':CASES,'scope':'Reweight existing frozen top-100 hits; do not retrieve new samples or change ranks.',
  'grouping':'Connected components of GSEs co-assigned to a GSM and explicit GEO SubSeries/SuperSeries relations. Unsampled linked parent/child nodes may join components.',
  'not_grouping_on':'Disease, pathway scores, affiliation links, shared publications, or mere similarity.',
  'primary_weight':'For query with M linked study groups and n_g retrieved hits in group g, each hit gets 1/(M*n_g). Average raw 50-score profiles; no within-group L2 normalization.',
  'reference':'Original 100-hit arithmetic mean, each hit weight 1/100.',
  'representative_sensitivity':'Highest-ranked saved hit in each linked study group, equal group weight. No replacement from outside the top 100.',
  'evaluation':'Pearson/Spearman across the same 50 Hallmark coordinates and cosine of query versus each aggregate profile; descriptive, not independent validation.',
  'repeated_material':'Retain and flag audit duplicate-person/specimen candidates. Study balancing does not deduplicate donors or prove cohort independence.',
  'uncertainty':'No confidence intervals or p-values; groups can overlap biologically and are selected by retrieval.'}
 (OUT/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 hits=pd.read_csv(AUDIT/'all_hits.csv').fillna('');studies=pd.read_csv(AUDIT/'geo_studies.csv').fillna('')
 hits=hits[hits.query_cancer.isin(CASES)].sort_values(['query_cancer','rank']).reset_index(drop=True)
 assert len(hits)==400 and hits.groupby('query_cancer').size().eq(100).all()
 assert not hits.duplicated(['query_cancer','gsm']).any()
 original=hits[['query_cancer','rank','gsm','similarity']].copy()
 ids,mapping,edges=group_studies(hits,studies);hits['study_group_id']=ids
 mapping.to_csv(OUT/'gse_to_study_groups.csv',index=False);edges.to_csv(OUT/'study_group_link_evidence.csv',index=False)
 queries=pd.read_csv(BENCH/'data/tcga_centroid_hallmark_profiles.csv',index_col=0)
 saved=pd.read_csv(BENCH/'data/retrieved_archs4_mean_hallmark_profiles.csv',index_col=0)
 db=pd.read_parquet(ARCH/'results/archs4_query_database_manifest.parquet').sort_values('matrix_row')
 scores=np.load(ARCH/'work/archs4_hallmark_scores.float32.npy',mmap_mode='r')
 assert scores.shape==(510709,50)
 assert db.iloc[hits.archs4_row.to_numpy(int)].gsm.tolist()==hits.gsm.tolist()
 x=np.asarray(scores[hits.archs4_row.to_numpy(int)],dtype=np.float64);assert np.isfinite(x).all()
 names=queries.columns.tolist();values=pd.DataFrame(x,columns=names)
 groupmeans=[];rep_rows=[];profiles=[];summary=[];weight_summary=[];group_metrics=[]
 duplicate=pd.read_csv(AUDIT/'possible_repeated_specimens.csv')
 hits['repeated_person_or_specimen_label_flag']=hits.gsm.isin(duplicate.gsm)
 hits['original_weight']=.01
 for cancer in CASES:
  indices=np.flatnonzero(hits.query_cancer.eq(cancer));part=hits.iloc[indices].copy();data=values.iloc[indices].copy()
  counts=part.study_group_id.value_counts();m=len(counts)
  w=part.study_group_id.map(lambda g:1/(m*counts[g])).to_numpy(float)
  assert np.isclose(w.sum(),1,atol=1e-12)
  hits.loc[indices,'study_balanced_weight']=w
  original_profile=x[indices].mean(0);balanced_profile=np.einsum('i,ij->j',w,x[indices])
  assert np.allclose(original_profile,saved.loc[cancer],rtol=3e-6,atol=3e-6)
  data['study_group_id']=part.study_group_id.to_numpy();means=data.groupby('study_group_id')[names].mean()
  assert np.allclose(means.mean(0),balanced_profile,rtol=0,atol=1e-12)
  means.insert(0,'query_cancer',cancer);groupmeans.append(means.reset_index())
  rep=part.sort_values('rank').drop_duplicates('study_group_id',keep='first')
  assert len(rep)==m
  for r in rep.itertuples():assert r.rank==part[part.study_group_id.eq(r.study_group_id)]['rank'].min()
  rep_rows.append(rep)
  representative_profile=values.iloc[rep.index][names].mean(0).to_numpy()
  q=queries.loc[cancer].to_numpy();method_profiles={
   'original_top100':original_profile,'equal_study_mean':balanced_profile,'one_top_hit_per_study':representative_profile}
  for method,profile in method_profiles.items():
   met=metrics(q,profile)
   profiles.append({'query_cancer':cancer,'aggregation':method,**dict(zip(names,profile))})
   summary.append({'query_cancer':cancer,'aggregation':method,'original_hits':100,'linked_study_groups':m,
    'contributing_hits':m if method=='one_top_hit_per_study' else 100,**met,
    'profile_spearman_vs_original':metrics(original_profile,profile)['spearman']})
  for gid,n in counts.items():
   group=part[part.study_group_id.eq(gid)]
   met=metrics(q,means.loc[gid,names].to_numpy(dtype=float))
   group_metrics.append({'query_cancer':cancer,'study_group_id':gid,'hit_count':int(n),**met})
   component=mapping[mapping.study_group_id.eq(gid)].iloc[0].component_gse_accessions
   weight_summary.append({'query_cancer':cancer,'study_group_id':gid,'component_gse_accessions':component,
    'retrieved_gse_accessions':';'.join(sorted(set(g for v in group.series_id for g in GSE.findall(v)))),
    'hit_count':int(n),'original_total_weight':n/100,'balanced_total_weight':1/m,
    'per_hit_balanced_weight':1/(m*n),'highest_rank':int(group['rank'].min()),
    'representative_gsm':rep[rep.study_group_id.eq(gid)].iloc[0].gsm,
    'gsm_accessions':';'.join(group.sort_values('rank').gsm),
    'repeated_label_hit_count':int(group.repeated_person_or_specimen_label_flag.sum())})
  print(f'{cancer}: {m} linked study groups; largest original share {counts.iloc[0]/100:.0%}, balanced share {1/m:.1%}',flush=True)
 pd.testing.assert_frame_equal(original,hits[['query_cancer','rank','gsm','similarity']],check_exact=True)
 hitweights=hits.groupby(['query_cancer','study_group_id']).study_balanced_weight.sum()
 for cancer in CASES:
  assert np.allclose(hitweights.loc[cancer],1/len(hitweights.loc[cancer]),rtol=0,atol=1e-12)
 weights=pd.DataFrame(weight_summary);summary=pd.DataFrame(summary);profiles=pd.DataFrame(profiles)
 summary.to_csv(OUT/'profile_concordance.csv',index=False);profiles.to_csv(OUT/'aggregate_hallmark_profiles.csv',index=False)
 pd.concat(groupmeans,ignore_index=True).to_csv(OUT/'study_mean_hallmark_profiles.csv',index=False)
 pd.DataFrame(group_metrics).to_csv(OUT/'per_study_profile_concordance.csv',index=False)
 hits.to_csv(OUT/'weighted_hits_with_metadata.csv',index=False);weights.to_csv(OUT/'study_weights_and_members.csv',index=False)
 reps=pd.concat(rep_rows).sort_values(['query_cancer','rank']);reps.to_csv(OUT/'one_top_hit_per_study.csv',index=False)
 for cancer in CASES:
  hits[hits.query_cancer.eq(cancer)].to_csv(OUT/f'{cancer}_weighted_hits.csv',index=False)
  reps[reps.query_cancer.eq(cancer)].to_csv(OUT/f'{cancer}_one_per_study.csv',index=False)
 style();plot(queries,profiles,summary)
 write_report(summary,weights,pd.DataFrame(group_metrics))
 qa={'status':'passed','original_ranks_and_similarities_unchanged':True,'original_profiles_reproduced':True,
  'within_query_hit_weights_sum_to_one':True,'within_query_study_weights_equal':True,
  'weighted_mean_matches_equal_mean_of_study_means_atol':1e-12,
  'representatives_selected_by_original_rank_only':True,'hit_rows':400,
  'study_group_counts':{c:int(weights.query_cancer.eq(c).sum()) for c in CASES}}
 (OUT/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),
  'input_sha256':{str(p.relative_to(BENCH)):sha(p) for p in [AUDIT/'all_hits.csv',AUDIT/'geo_studies.csv',AUDIT/'possible_repeated_specimens.csv',BENCH/'data/tcga_centroid_hallmark_profiles.csv',ARCH/'work/archs4_hallmark_scores.float32.npy',ARCH/'results/archs4_query_database_manifest.parquet']},
  'plan':plan,'retrieval_rerun':False,'inference_rerun':False,'original_results_overwritten':False,
  'limitations':['Study-linked components are operational grouping units, not proven independent biological cohorts.',
   'Equal-study weighting acts only within the original top 100; it cannot introduce studies absent from those hits.',
   'Patient/specimen repetitions and training-reference exposure remain; see the four-case audit.',
   'Concordance remains conditioned on selection by these same predicted profiles.',
   'No independent expression validation, pathway-activation inference, confidence intervals, or statistical superiority claims.']}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 add_notebook();print(summary.to_string(index=False),flush=True)


def plot(queries,profiles,summary):
 rows=[];labels=[]
 short={'original_top100':'Original top-100 mean','equal_study_mean':'Equal-study mean','one_top_hit_per_study':'One top hit per study'}
 for c in CASES:
  rows.append(queries.loc[c].to_numpy());labels.append(c+' query')
  for method in short:
   p=profiles[profiles.query_cancer.eq(c)&profiles.aggregation.eq(method)].iloc[0]
   n=int(summary[summary.query_cancer.eq(c)&summary.aggregation.eq(method)].iloc[0].linked_study_groups)
   rows.append(p[queries.columns].to_numpy(dtype=float));labels.append(c+' '+short[method]+(f' ({n} groups)' if method!='original_top100' else ''))
 matrix=pd.DataFrame(rows,index=labels,columns=queries.columns)
 order=queries.var().sort_values(ascending=False,kind='stable').index;matrix=matrix[order]
 matrix.to_csv(OUT/'heatmap_values.csv')
 fig,ax=plt.subplots(figsize=(183/25.4,6.3));bound=np.abs(matrix.to_numpy()).max()
 im=ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-bound,vmax=bound)
 ax.set(xticks=range(50),xticklabels=order,yticks=range(len(matrix)),yticklabels=labels)
 ax.tick_params(axis='x',rotation=90,length=0,pad=3);ax.tick_params(axis='y',length=0,pad=3)
 for i,label in enumerate(ax.get_yticklabels()):
  if i%4==0:label.set_fontweight('bold')
 for y in [3.5,7.5,11.5]:ax.axhline(y,color='black',lw=.6)
 fig.colorbar(im,ax=ax,fraction=.025,pad=.02).set_label('Predicted score (GTEx target units)')
 ax.set_title('Retrieved profiles after balancing linked studies',pad=12)
 fig.subplots_adjust(left=.37,right=.91,top=.92,bottom=.31);save(fig,'study_balanced_hallmark_profiles')
 fig,axes=plt.subplots(1,3,figsize=(183/25.4,2.7),sharey=True)
 colors={'original_top100':'#999999','equal_study_mean':'#0072B2','one_top_hit_per_study':'#D55E00'}
 markers={'original_top100':'o','equal_study_mean':'s','one_top_hit_per_study':'^'}
 for ax,metric in zip(axes,['pearson','spearman','cosine']):
  for method,offset in zip(short,[-.18,0,.18]):
   y=np.arange(4);x=summary[summary.aggregation.eq(method)].set_index('query_cancer').loc[CASES,metric]
   ax.scatter(x,y+offset,color=colors[method],marker=markers[method],s=16,zorder=3)
  ax.set(xlim=(-.05,1.03),xticks=[0,.5,1],yticks=range(4),yticklabels=CASES,xlabel='Query–retrieved profile agreement')
  ax.set_title(metric.capitalize());ax.invert_yaxis();ax.axvline(0,color='#DDDDDD',lw=.6)
  ax.tick_params(axis='y',length=0)
 handles=[Line2D([],[],color=colors[m],marker=markers[m],linestyle='none',label=short[m],markersize=4) for m in short]
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False,fontsize=7)
 fig.subplots_adjust(left=.09,right=.98,top=.84,bottom=.31,wspace=.25);save(fig,'study_balanced_profile_concordance')


def write_report(summary,weights,perstudy):
 lines=['# Study-balanced retrieval sensitivity','',
  'The original top-100 hits are retained. This run reweights saved results; it does not search for a new set of 100 samples or change the retrieval ranks.','',
  '## Group definition and weighting','',
  'GSEs sharing a GSM and explicit GEO SubSeries/SuperSeries relations form connected components. Each component receives equal weight within its query; its own retrieved hits are averaged first. Shared publications, disease descriptions and mere affiliation do not merge groups. Group definitions and edge evidence are exported. These operational units are not proven independent biological cohorts.','',
  'A second sensitivity retains only the highest-ranked saved hit per component. No samples outside the original top 100 are introduced.','',
  '## Query agreement across 50 Hallmarks','',
  '| Query | Linked study groups | Original Spearman | Equal-study Spearman | One-per-study Spearman | Original largest group share | Balanced share per group |',
  '|---|---:|---:|---:|---:|---:|---:|']
 for cancer in CASES:
  m=summary[summary.query_cancer.eq(cancer)].set_index('aggregation');w=weights[weights.query_cancer.eq(cancer)]
  lines.append(f"| {cancer} | {len(w)} | {m.loc['original_top100','spearman']:.6f} | {m.loc['equal_study_mean','spearman']:.6f} | {m.loc['one_top_hit_per_study','spearman']:.6f} | {w.original_total_weight.max():.1%} | {w.balanced_total_weight.iloc[0]:.1%} |")
 lines+=['','These are correlations across 50 coordinates of aggregate profiles, not means of patient correlations, independent validation, or confidence intervals. Scores are model predictions of GTEx-standardized rank targets, not measured pathway activation.','',
  '## Limits','',
  '- Equal group weights reduce dominance by prolific studies inside the saved top 100; they do not establish batch correction or remove unmeasured confounding.',
  '- A study can contain repeated specimens, several conditions or multiple cohorts. One-per-study examples need not be biologically independent, including flagged labels shared across studies.',
  '- Retrieval was selected using these same scores. Similarity remains selection-conditioned.',
  '- The complete reference includes training, validation and unseen split samples; no unseen-only search was performed.',
  '- This is a sensitivity analysis of existing hits, not a study-capped full-atlas retrieval.','',
  '## Files','',
  '- `profile_concordance.csv`: all Pearson, Spearman and cosine comparisons.',
  '- `weighted_hits_with_metadata.csv`: original ranks/scores plus per-hit weights and repeated-label flags.',
  '- `study_weights_and_members.csv`: sample counts, total study weights, GSM lists, GSE components and representatives.',
  '- `gse_to_study_groups.csv`, `study_group_link_evidence.csv`: operational grouping and provenance.',
  '- `study_mean_hallmark_profiles.csv`, `aggregate_hallmark_profiles.csv`: unrounded score profiles.',
  '- `one_top_hit_per_study.csv` and cancer-specific files: representative samples chosen by original rank.',
  '- `per_study_profile_concordance.csv`: query agreement of individual group means.',
  '- `heatmap_values.csv`: exact plotted values.',
  '- `analysis_plan.json`, `provenance.json`, `qa.json`: definitions, source hashes and validation.','']
 (OUT/'ANALYSIS_REPORT.md').write_text('\n'.join(lines))


def add_notebook():
 import nbformat
 p=BENCH/'hallmark_retrieval.ipynb';nb=nbformat.read(p,as_version=4);tag='study-balanced-retrieval'
 nb.cells=[c for c in nb.cells if tag not in c.metadata.get('tags',[])]
 md=nbformat.v4.new_markdown_cell('''## Study-balanced retrieval sensitivity

The original BRCA/LUAD/HNSC/LGG top-100 lists remain fixed. Linked GSEs are grouped using shared GSM membership and explicit GEO parent/child series relations. The primary sensitivity averages the predicted 50-Hallmark profiles within each linked study group, then gives all represented groups equal weight. A second view retains one highest-ranked saved hit per group. These are aggregation sensitivities, not new full-atlas retrievals.

Group counts are operational metadata units, not proven independent cohorts. Repeated material, uncertain clinical labels, and training-reference exposure remain. Agreement across the same scores used for retrieval is selection-conditioned, not independent biological validation.

[Analysis report](results/study_balanced_retrieval/ANALYSIS_REPORT.md), [weights and study memberships](results/study_balanced_retrieval/study_weights_and_members.csv), and [one hit per linked study](results/study_balanced_retrieval/one_top_hit_per_study.csv).
''')
 code=nbformat.v4.new_code_cell('''BALANCED = PACKAGE / 'results' / 'study_balanced_retrieval'
assert json.loads((BALANCED / 'qa.json').read_text())['status'] == 'passed'
display(pd.read_csv(BALANCED / 'profile_concordance.csv'))
from IPython.display import Image
for name in ['study_balanced_hallmark_profiles.png', 'study_balanced_profile_concordance.png']:
    display(Image(filename=str(BALANCED / name)))
''')
 for c in [md,code]:c.metadata['tags']=[tag]
 at=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Expression baseline')),len(nb.cells)-1)
 nb.cells[at:at]=[md,code];nbformat.write(nb,p)

if __name__=='__main__':main()
