#!/usr/bin/env python3
"""Explain frozen Hallmark retrieval with exact contributions and centroid specificity.

No fitting, backbone/head inference, retrieval reranking, or gene-set enrichment.
Clinical descriptions are conservative metadata proxies, not pathology diagnoses.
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BENCH=Path(__file__).resolve().parents[1]
ARCH=BENCH/'research_archive/tcga_archs4_state_retrieval'
OUT=BENCH/'results/three_cancer_program_analysis'
PRIMARY=['BRCA','LUAD','HNSC']
COLORS={'same-cancer-associated':'#0072B2','other-cancer-associated':'#D55E00',
        'nonmalignant/experimental':'#009E73','related/ambiguous':'#999999'}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def normalize(x):
 norms=np.linalg.norm(x,axis=1,keepdims=True);assert (norms>0).all()
 return x/norms


def metadata_group(row):
 """Literal, reviewable rule groups; never infer numeric histology codes."""
 c=row.query_cancer
 source=' '.join(str(row.get(k,'')) for k in ['title','source_name_ch1']).lower()
 t=' '.join(str(row.get(k,'')) for k in ['title','source_name_ch1','characteristics_ch1']).lower()
 if re.search(r'\bnormal\b|\bhealthy\b',source) or re.search(r'endothel|ulcerative colitis|tissue:\s*(?:human\s+)?normal',t):
  return 'nonmalignant/experimental','Explicit normal/healthy label or endothelial/colitis experiment'
 breast=bool(re.search(r'breast|mammary',t));lung=bool(re.search(r'lung|nscl|luad|ladc',t))
 head=bool(re.search(r'head.and.neck|hnscc|ocscc|oscs|oral|oropharyn|laryn|hypopharyn|gingiva|tongue',t))
 cancer=bool(re.search(r'cancer|carcinoma|tumou?r|neoplast|lymphoma|nscl|luad|hnscc|ocscc|glioma|astrocyt|oligodend',t))
 if c=='BRCA' and breast and cancer:return 'same-cancer-associated','Breast/mammary and malignancy descriptions, including breast-origin metastases'
 if c=='LUAD' and lung and re.search(r'adenocarcinoma|luad|ladc',t):return 'same-cancer-associated','Lung/NSCLC context and explicit adenocarcinoma/LUAD/LADC description'
 if c=='HNSC' and head:return 'same-cancer-associated','Explicit head/neck-associated site or HNSCC/OCSCC description; histology not independently verified'
 if c=='LGG' and re.search(r'glioma|astrocyt|oligodend',t) and not re.search(r'glioblastoma|\bgbm\b',t):return 'same-cancer-associated','Glioma/astrocytoma/oligodendroglial description; exact grade not independently verified'
 if c=='LUAD' and lung and not re.search(r'squamous',t):return 'related/ambiguous','Lung/NSCLC description with unresolved histologic subtype'
 if c=='HNSC' and re.search(r'squamous',t) and not re.search(r'lung|esophag|cervi|skin|bladder',t):return 'related/ambiguous','Squamous carcinoma without explicit anatomical site'
 if c=='LGG' and re.search(r'brain|neural|cortex',t) and not cancer:return 'related/ambiguous','Brain-associated description without specific glioma diagnosis'
 known_other=bool(re.search(r'lung|nscl|breast|mammary|gastric|stomach|esophag|ovarian|endometri|gallbladder|rectal|coecum|colorect|cholangiocarcinoma|salivary|cervi|urothel|bladder|thyroid|prostate|lymphoma|hnscc|head.and.neck|glioblastoma|\bgbm\b',t))
 if cancer and known_other:return 'other-cancer-associated','Malignancy-associated description with another explicit site/subtype'
 return 'related/ambiguous','Insufficient explicit metadata for a specific cancer/site assignment'


def style():
 for p in font_manager.findSystemFonts():
  if Path(p).stem.lower().startswith('arial'):font_manager.fontManager.addfont(p)
 font=font_manager.findfont('Arial',fallback_to_default=True)
 plt.rcParams.update({'font.family':'Arial','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8.5,
  'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none',
  'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
 return font


def save(fig,stem):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=600)
 plt.close(fig)


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 print('Explaining frozen profiles and top-100 hits; no inference or retrieval rerun.',flush=True)
 plan={'primary_cases':PRIMARY,'contrasting_case_rule':'Largest mean raw cosine distance to the other 31 cancer centroid profiles, among candidates outside the three primary cases; ties broken alphabetically.',
  'selection_status':'Exploratory data-derived case selection, not an independently selected validation panel.',
  'raw_contribution':'unit(query)[j] * unit(hit)[j]; exact signed cosine decomposition',
  'specificity_contribution':'(unit(query)[j] - mean(unit(other 31 cancer centroids))[j]) * unit(hit)[j]',
  'specificity_endpoint':'own query cosine minus equally weighted mean cosine to the other 31 centroids; descriptive and selection-conditioned',
  'generic_profile':'Equally weighted raw mean of 32 cancer centroids, subsequently normalized for cosine',
  'example_selection':'Per case: first two ranked same-cancer-associated and other-cancer-associated hits, plus first nonmalignant/experimental hit if present. Never select on attribution patterns.',
  'metadata_groups':'Literal descriptions only; numeric histology codes not decoded; uncertain site/subtype retained as related/ambiguous.',
  'original_top100_ranks_changed':False}
 (OUT/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 source=BENCH/'data/tcga_centroid_hallmark_profiles.csv';queries=pd.read_csv(source,index_col=0)
 cancers=queries.index.astype(str).tolist();hallmarks=queries.columns.tolist();q=queries.to_numpy(dtype=np.float64);u=normalize(q)
 assert q.shape==(32,50) and np.isfinite(q).all()
 prov=_load_benchmark_json(ARCH/'results/provenance.json');assert prov['hallmarks']==hallmarks
 tm=pd.read_parquet(ARCH/'results/tcga_query_manifest.parquet').sort_values('matrix_row').reset_index(drop=True)
 db=pd.read_parquet(ARCH/'results/archs4_query_database_manifest.parquet').sort_values('matrix_row').reset_index(drop=True)
 th=np.load(ARCH/'work/tcga_hallmark_scores.float32.npy',mmap_mode='r');ah=np.load(ARCH/'work/archs4_hallmark_scores.float32.npy',mmap_mode='r')
 assert th.shape==(9816,50) and ah.shape==(510709,50)
 recomputed=np.stack([np.asarray(th[tm.cohort.eq(c)]).mean(0) for c in cancers])
 assert np.allclose(recomputed,q,rtol=1e-6,atol=1e-6), 'Query cache mismatch'
 pairwise=u@u.T;dist=1-pairwise
 pairs=pd.DataFrame(dist,index=cancers,columns=cancers);pairs.to_csv(OUT/'all_cancer_cosine_distances.csv')
 ranking=pd.DataFrame({'cancer':cancers,'mean_cosine_distance_to_other31':dist.sum(1)/31,
  'mean_cosine_distance_to_primary3':dist[:,[cancers.index(c) for c in PRIMARY]].mean(1),
  'profile_l2_norm':np.linalg.norm(q,axis=1),'query_patients':[int(tm.cohort.eq(c).sum()) for c in cancers]})
 ranking=ranking.sort_values(['mean_cosine_distance_to_other31','cancer'],ascending=[False,True]).reset_index(drop=True)
 ranking.insert(0,'distance_rank',np.arange(1,33));ranking.to_csv(OUT/'contrasting_cancer_ranking.csv',index=False)
 contrast=ranking[~ranking.cancer.isin(PRIMARY)].iloc[0].cancer;cases=PRIMARY+[contrast]
 # Rank-correlation sensitivity is descriptive; it does not change primary selection.
 rank_u=normalize(queries.T.rank().T.to_numpy()-queries.T.rank().T.to_numpy().mean(1,keepdims=True))
 rank_similarity=rank_u@rank_u.T
 sensitivity=pd.DataFrame({'cancer':cancers,'mean_spearman_distance_to_other31':(1-rank_similarity).sum(1)/31}).sort_values('mean_spearman_distance_to_other31',ascending=False)
 sensitivity.to_csv(OUT/'contrast_rank_correlation_sensitivity.csv',index=False)
 all_hits=pd.read_parquet(ARCH/'results/top100_centroid_hallmark50_cosine.parquet')
 audit_folder='four_cancer_hit_audit' if (BENCH/'results/four_cancer_hit_audit/all_hits.csv').exists() else 'three_cancer_hit_audit'
 audit_path=BENCH/'results'/audit_folder/'all_hits.csv'
 primary_audit=pd.read_csv(audit_path).fillna('')
 hits=all_hits[all_hits.query_cancer.isin(cases)].sort_values(['query_cancer','rank']).copy()
 assert len(hits)==400 and not hits.duplicated(['query_cancer','gsm']).any()
 for c,g in hits.groupby('query_cancer'):assert g['rank'].tolist()==list(range(1,101))
 assert set(hits[hits.query_cancer.isin(PRIMARY)].gsm)==set(primary_audit[primary_audit.query_cancer.isin(PRIMARY)].gsm)
 vectors=np.asarray(ah[hits.archs4_row.to_numpy(int)],dtype=np.float64)
 assert db.iloc[hits.archs4_row.to_numpy(int)].gsm.to_list()==hits.gsm.to_list()
 v=normalize(vectors);all_cos=v@u.T;generic=q.mean(0);generic=generic/np.linalg.norm(generic)
 group_info=hits.apply(metadata_group,axis=1);hits['metadata_group']=[x[0] for x in group_info];hits['metadata_group_rule']=[x[1] for x in group_info]
 audited=set(primary_audit.query_cancer.unique())
 hits['identity_audit_scope']=np.where(hits.query_cancer.isin(audited),'Covered by '+audit_folder+' ID/GEO/embedding audit; independence not proven','Not covered by the full GEO identity audit')
 audit_fields=['query_cancer','gsm','audit_status','query_identifier_match','exact_quantized_tcga_embedding_matches','near_identical_embedding_flag']
 hits=hits.merge(primary_audit[audit_fields].rename(columns={'audit_status':'identity_audit_status'}),on=['query_cancer','gsm'],how='left',validate='one_to_one',sort=False)
 hits['gsm_url']=hits.gsm.map(lambda x:f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={x}')
 contributions=[];summary_rows=[];profile_rows=[]
 for idx,hit in enumerate(hits.itertuples()):
  ci=cancers.index(hit.query_cancer);other=np.arange(32)!=ci;raw=u[ci]*v[idx];specific=(u[ci]-u[other].mean(0))*v[idx]
  own=float(all_cos[idx,ci]);other_mean=float(all_cos[idx,other].mean());others_sorted=np.argsort(-all_cos[idx],kind='stable');own_rank=int(np.flatnonzero(others_sorted==ci)[0]+1)
  assert np.isclose(raw.sum(),own,atol=1e-12)
  assert np.isclose(specific.sum(),own-other_mean,atol=1e-12)
  assert np.isclose(own,hit.similarity,atol=2e-6,rtol=0), (hit.query_cancer,hit.gsm,own,hit.similarity)
  pos=raw[raw>0].sum();shared_low=(q[ci]<0)&(vectors[idx]<0);shared_high=(q[ci]>0)&(vectors[idx]>0)
  hits.loc[hits.index[idx],'recomputed_cosine']=own
  hits.loc[hits.index[idx],'own_centroid_rank_of32']=own_rank
  hits.loc[hits.index[idx],'best_matching_centroid']=cancers[others_sorted[0]]
  hits.loc[hits.index[idx],'mean_other31_cosine']=other_mean
  hits.loc[hits.index[idx],'own_minus_mean_other31_cosine']=own-other_mean
  hits.loc[hits.index[idx],'own_minus_best_other_cosine']=own-float(all_cos[idx,other].max())
  hits.loc[hits.index[idx],'generic_cancer_profile_cosine']=float(v[idx]@generic)
  hits.loc[hits.index[idx],'own_minus_generic_cosine']=own-float(v[idx]@generic)
  hits.loc[hits.index[idx],'shared_low_positive_mass_fraction']=float(raw[shared_low].sum()/pos)
  hits.loc[hits.index[idx],'shared_high_positive_mass_fraction']=float(raw[shared_high].sum()/pos)
  hits.loc[hits.index[idx],'top5_positive_mass_fraction']=float(np.sort(raw[raw>0])[-5:].sum()/pos)
  raw_order=np.argsort(-raw);specific_order=np.argsort(-specific)
  for j,hallmark in enumerate(hallmarks):
   state='shared higher predicted score' if shared_high[j] else 'shared lower predicted score' if shared_low[j] else 'opposite sign/zero'
   contributions.append({'query_cancer':hit.query_cancer,'gsm':hit.gsm,'retrieval_rank':hit.rank,'metadata_group':hit.metadata_group,
    'hallmark':hallmark,'query_score':q[ci,j],'hit_score':vectors[idx,j],'raw_cosine_contribution':raw[j],
    'query_specific_contribution':specific[j],'score_sign_relationship':state,
    'raw_contribution_rank':int(np.flatnonzero(raw_order==j)[0]+1),'specific_contribution_rank':int(np.flatnonzero(specific_order==j)[0]+1)})
   profile_rows.append({'query_cancer':hit.query_cancer,'gsm':hit.gsm,'retrieval_rank':hit.rank,'hallmark':hallmark,'score':vectors[idx,j]})
 # Validate averaged retrieved profiles against the packaged heatmap evidence.
 saved_mean=pd.read_csv(BENCH/'data/retrieved_archs4_mean_hallmark_profiles.csv',index_col=0)
 for c in cases:
  mask=hits.query_cancer.eq(c).to_numpy()
  assert np.allclose(vectors[mask].mean(0),saved_mean.loc[c],rtol=3e-6,atol=3e-6),c
 cdf=pd.DataFrame(contributions);cdf.to_csv(OUT/'per_hit_hallmark_contributions.csv',index=False)
 pd.DataFrame(profile_rows).to_csv(OUT/'retrieved_hallmark_scores.csv',index=False)
 hits.to_csv(OUT/'annotated_hits_and_specificity.csv',index=False)
 for c in cases:hits[hits.query_cancer.eq(c)].to_csv(OUT/f'{c}_explained_hits.csv',index=False)
 cdf[cdf.raw_contribution_rank.le(8)].to_csv(OUT/'top_raw_contributors.csv',index=False)
 cdf[cdf.specific_contribution_rank.le(8)].to_csv(OUT/'top_query_specific_contributors.csv',index=False)
 percase=cdf.groupby(['query_cancer','hallmark'],as_index=False).agg(mean_raw_contribution=('raw_cosine_contribution','mean'),mean_specific_contribution=('query_specific_contribution','mean'),mean_hit_score=('hit_score','mean'),query_score=('query_score','first'))
 pergroup=cdf.groupby(['query_cancer','metadata_group','hallmark'],as_index=False).agg(hits=('gsm','nunique'),mean_raw_contribution=('raw_cosine_contribution','mean'),mean_specific_contribution=('query_specific_contribution','mean'),mean_hit_score=('hit_score','mean'))
 percase['score_sign_relationship']=np.where((percase.query_score>0)&(percase.mean_hit_score>0),'shared higher predicted score',np.where((percase.query_score<0)&(percase.mean_hit_score<0),'shared lower predicted score','opposite sign/zero'))
 percase.to_csv(OUT/'mean_program_contributions.csv',index=False);pergroup.to_csv(OUT/'contributions_by_metadata_group.csv',index=False)
 # Equal-weight recorded-series-group sensitivity, not independent-study inference.
 cc=cdf.merge(hits[['query_cancer','gsm','series_id']],on=['query_cancer','gsm'],validate='many_to_one')
 balanced=cc.groupby(['query_cancer','metadata_group','series_id','hallmark'],as_index=False)[['raw_cosine_contribution','query_specific_contribution']].mean()
 balanced.groupby(['query_cancer','metadata_group','hallmark'],as_index=False)[['raw_cosine_contribution','query_specific_contribution']].mean().to_csv(OUT/'recorded_series_group_balanced_contributions.csv',index=False)
 own_profiles=queries.loc[cases].copy();own_profiles.to_csv(OUT/'selected_query_profiles.csv')
 sim_long=[]
 for row,hit in enumerate(hits.itertuples()):
  for ci,cancer in enumerate(cancers):sim_long.append({'query_cancer':hit.query_cancer,'gsm':hit.gsm,'comparison_cancer':cancer,'cosine':all_cos[row,ci]})
 pd.DataFrame(sim_long).to_csv(OUT/'hit_similarity_to_all32_centroids.csv',index=False)
 for c,part in hits.groupby('query_cancer'):
  summary_rows.append({'query_cancer':c,'hits':len(part),'unique_gsm':part.gsm.nunique(),
   'own_centroid_rank1_count':int(part.own_centroid_rank_of32.eq(1).sum()),'own_centroid_top3_count':int(part.own_centroid_rank_of32.le(3).sum()),
   'median_own_centroid_rank':float(part.own_centroid_rank_of32.median()),
   'median_own_minus_mean_other31_cosine':float(part.own_minus_mean_other31_cosine.median()),
   'median_own_minus_generic_cosine':float(part.own_minus_generic_cosine.median()),
   'median_shared_low_positive_mass_fraction':float(part.shared_low_positive_mass_fraction.median()),
   'median_top5_positive_mass_fraction':float(part.top5_positive_mass_fraction.median()),
   'recorded_series_groups':part.series_id.nunique(),**{g+'_count':int(part.metadata_group.eq(g).sum()) for g in COLORS}})
 summary=pd.DataFrame(summary_rows);summary.to_csv(OUT/'case_summary.csv',index=False)
 examples=[]
 for c in cases:
  part=hits[hits.query_cancer.eq(c)].sort_values('rank')
  for group,n in [('same-cancer-associated',2),('other-cancer-associated',2),('nonmalignant/experimental',1)]:
   examples.append(part[part.metadata_group.eq(group)].head(n))
 examples=pd.concat(examples,ignore_index=True);examples.to_csv(OUT/'selected_examples.csv',index=False)
 font=style();make_plots(queries,hallmarks,cases,hits,vectors,examples,percase,ranking)
 evidence={'identity_audit_all_hits':sha(audit_path),**{p.name:sha(p) for p in [source,ARCH/'work/tcga_hallmark_scores.float32.npy',ARCH/'work/archs4_hallmark_scores.float32.npy',ARCH/'results/top100_centroid_hallmark50_cosine.parquet',ARCH/'results/tcga_query_manifest.parquet',ARCH/'results/archs4_query_database_manifest.parquet']}}
 qa={'status':'passed','query_profile_cache_match':True,'retrieved_profile_cache_match':True,'saved_cosines_reproduced_atol':2e-6,'raw_contributions_sum_to_cosine_atol':1e-12,'specificity_contributions_sum_to_margin_atol':1e-12,'hit_rows':len(hits),'contribution_rows':len(cdf),'scores_per_hit':50,'original_ranks_unchanged':True}
 (OUT/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'inputs_sha256':evidence,'script_sha256':sha(Path(__file__)),'plan':plan,'contrasting_case':contrast,'font_file':font,
  'model_inference_rerun':False,'head_refit':False,'retrieval_rerun':False,'limitations':[
   'All hit-specific results are conditioned on selection by the same Hallmark cosine scores.',
   'No independent expression-based confirmation of the retrieved sample pathways was performed.',
   'Scores predict GTEx-standardized rank means; signs are not direct measurements of pathway activation.',
   'Metadata grouping is a conservative literal description proxy, not independent pathology.',
   'Other-cancer centroid comparisons are descriptive and do not estimate held-out diagnostic accuracy.',
   'Fourth-case selection is data-derived within these 32 cached profiles and is not a universal biological outlier claim.',
   'Identity/GEO audit coverage is recorded per hit; negative screens do not prove biological independence.',
   'Equal weight per recorded series group does not resolve nested GSEs or biological duplicates.']}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 write_report(cases,contrast,summary,ranking,percase,hits,sensitivity)
 add_notebook_section()
 print(summary.to_string(index=False));print('Contrasting case:',contrast,flush=True)


def make_plots(queries,hallmarks,cases,hits,vectors,examples,percase,ranking):
 rows=[];labels=[];keys=[]
 for c in cases:
  rows.append(queries.loc[c].to_numpy());labels.append(c+' query');keys.append({'label':labels[-1],'query_cancer':c,'gsm':'QUERY','metadata_group':'query'})
  for e in examples[examples.query_cancer.eq(c)].itertuples():
   ix=np.flatnonzero(hits.query_cancer.eq(c)&hits.gsm.eq(e.gsm))[0];rows.append(vectors[ix]);labels.append(f'{e.gsm} ({c} #{e.rank})');keys.append({'label':labels[-1],'query_cancer':c,'gsm':e.gsm,'metadata_group':e.metadata_group})
 matrix=pd.DataFrame(rows,index=labels,columns=hallmarks)
 order=queries.var(axis=0).sort_values(ascending=False,kind='stable').index
 matrix=matrix[order];matrix.to_csv(OUT/'selected_profiles_heatmap_values.csv');pd.DataFrame(keys).to_csv(OUT/'selected_profiles_heatmap_row_key.csv',index=False)
 fig,ax=plt.subplots(figsize=(183/25.4,max(6.5,len(rows)*.17+2.2)))
 bound=float(np.abs(matrix.to_numpy()).max());im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-bound,vmax=bound,interpolation='nearest')
 ax.set(xticks=range(50),xticklabels=order,yticks=range(len(rows)),yticklabels=labels)
 ax.tick_params(axis='x',rotation=90,length=0,pad=3);ax.tick_params(axis='y',length=0,pad=3)
 for tick,key in zip(ax.get_yticklabels(),keys):
  if key['metadata_group']=='query':tick.set_fontweight('bold')
  else:tick.set_color(COLORS[key['metadata_group']])
 for i,key in enumerate(keys):
  if key['metadata_group']=='query' and i:ax.axhline(i-.5,color='black',lw=.6)
 fig.suptitle('Query and retrieved predicted Hallmark profiles',x=.59,y=.985,fontsize=8.5)
 from matplotlib.lines import Line2D
 handles=[Line2D([],[],color=COLORS[g],marker='s',linestyle='none',markersize=4,label=label)
          for g,label in [('same-cancer-associated','Same-cancer-associated'),('other-cancer-associated','Other cancer'),('nonmalignant/experimental','Nonmalignant/experimental')]]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.58,.96),ncol=3,
            frameon=False,fontsize=7,handletextpad=.4,columnspacing=.8)
 cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.02);cb.set_label('Predicted score (GTEx target units)')
 fig.subplots_adjust(left=.28,right=.91,top=.90,bottom=.30)
 save(fig,'selected_hallmark_profiles')
 fig,axes=plt.subplots(len(cases),1,figsize=(183/25.4,8.8))
 for ax,c in zip(axes,cases):
  q=percase[percase.query_cancer.eq(c)].copy();q['magnitude']=q.mean_specific_contribution.abs();q=q.nlargest(8,'magnitude').sort_values('mean_specific_contribution')
  ax.barh(q.hallmark,q.mean_specific_contribution,color=['#0072B2' if x>=0 else '#D55E00' for x in q.mean_specific_contribution],height=.65)
  ax.axvline(0,color='#555555',lw=.6);ax.set_title(c,loc='left');ax.set_xlabel('Mean contribution to own-minus-other-cancer similarity')
 fig.subplots_adjust(left=.36,right=.97,top=.96,bottom=.06,hspace=.9)
 save(fig,'query_specific_program_contributions')
 fig,ax=plt.subplots(figsize=(183/25.4,3.3));r=ranking.head(10).iloc[::-1]
 ax.barh(r.cancer,r.mean_cosine_distance_to_other31,color=['#0072B2' if c==cases[-1] else '#999999' for c in r.cancer])
 ax.set(xlabel='Mean cosine distance to the other 31 cancer profiles',title='Contrasting cancer selection (all 50 Hallmarks)');fig.subplots_adjust(left=.12,right=.97,top=.87,bottom=.18)
 save(fig,'contrasting_cancer_ranking')


def write_report(cases,contrast,summary,ranking,percase,hits,sensitivity):
 lines=['# Retrieval program attribution and cancer specificity','',
  'Frozen BRCA, LUAD, and HNSC top-100 results, plus an exploratory contrasting case. No model inference, fitting, or retrieval rerun.','',
  '## Contrasting case','',f'**{contrast}** has the largest mean raw cosine distance to the other 31 cancer centroids. Selection uses all 50 Hallmark coordinates; it is an exploratory, data-derived choice, not independent validation or a universal biological outlier claim. Brain-lineage differences may contribute to LGG separation.','',
  '| Cancer | Mean distance to other 31 | Mean distance to BRCA/LUAD/HNSC | Profile norm |','|---|---:|---:|---:|']
 for r in ranking.head(5).itertuples():lines.append(f'| {r.cancer} | {r.mean_cosine_distance_to_other31:.6f} | {r.mean_cosine_distance_to_primary3:.6f} | {r.profile_l2_norm:.3f} |')
 lines+=['',f'Rank-correlation sensitivity: top case is {sensitivity.iloc[0].cancer}; this does not alter the raw-cosine selection.','',
  '## What the contributions mean','',
  '- Raw contributions are the product of corresponding unit-normalized query/hit scores and sum exactly to cosine similarity.',
  '- Positive terms can reflect shared **higher** or shared **lower** predicted scores relative to GTEx-standardized targets. They do not, by themselves, establish pathway activation or suppression.',
  '- Query-specific contributions subtract the mean unit-normalized profile of the other 31 cancer centroids. They sum exactly to own-query cosine minus mean-other-cancer cosine. This highlights distinguishing dimensions without changing retrieval ranks.',
  '- The generic comparator is the normalized equally weighted raw mean of all 32 cancer profiles. It is a descriptive reference, not an independently fitted null model.',
  '- All comparisons remain conditioned on retrieval in this same score space. No independent expression validation or significance testing is claimed.','',
  '## Conditional specificity of selected hits','',
  '| Query | Own centroid ranks first /100 | Own centroid in first 3 /100 | Median own rank /32 | Median own-minus-mean-other cosine | Median shared-low fraction of positive contribution mass |',
  '|---|---:|---:|---:|---:|---:|']
 for r in summary.itertuples():lines.append(f'| {r.query_cancer} | {r.own_centroid_rank1_count} | {r.own_centroid_top3_count} | {r.median_own_centroid_rank:.1f} | {r.median_own_minus_mean_other31_cosine:.4f} | {r.median_shared_low_positive_mass_fraction:.3f} |')
 for c in cases:
  raw=percase[percase.query_cancer.eq(c)].nlargest(5,'mean_raw_contribution');specific=percase[percase.query_cancer.eq(c)].nlargest(5,'mean_specific_contribution')
  lines += ['',f'## {c}','',
   '- Largest mean raw contributions: '+', '.join(f'{r.hallmark} ({r.mean_raw_contribution:.4f}; {r.score_sign_relationship})' for r in raw.itertuples())+'.',
   '- Largest mean query-specific contributions: '+', '.join(f'{r.hallmark} ({r.mean_specific_contribution:.4f})' for r in specific.itertuples())+'.',
   '- Metadata groups: '+', '.join(f'{g}={n}' for g,n in hits[hits.query_cancer.eq(c)].metadata_group.value_counts().items())+'.']
 lines+=['','## Files','',
  '- `annotated_hits_and_specificity.csv`: all ranks, original descriptions, conservative group rules, and specificity measures.',
  '- `per_hit_hallmark_contributions.csv`: all 50 raw and query-specific terms per hit, score signs, and component ranks.',
  '- `top_raw_contributors.csv`, `top_query_specific_contributors.csv`: leading eight terms for each hit.',
  '- `contributions_by_metadata_group.csv`: same-cancer, other-cancer, nonmalignant/experimental, and uncertain group summaries.',
  '- `recorded_series_group_balanced_contributions.csv`: descriptive equal-series-group sensitivity; groups are not necessarily independent studies.',
  '- `selected_examples.csv`: examples chosen by original rank within metadata groups, not by favorable attribution.',
  '- `selected_profiles_heatmap_values.csv`: exact plotted scores; row identities and metadata categories are saved separately.',
  '- `contrasting_cancer_ranking.csv`: complete 32-cancer selection ranking; `contrast_rank_correlation_sensitivity.csv` checks another metric.',
  '- `analysis_plan.json`, `provenance.json`, `qa.json`: definitions, hashes, validation and limitations.','',
  '**Identity-audit scope:** per-hit coverage and status are recorded in `annotated_hits_and_specificity.csv`. The expanded [four-cancer audit](../four_cancer_hit_audit/AUDIT_REPORT.md) preserves exact-ID, embedding, GEO, repeated-material and exposure checks; negative screens do not prove biological independence. LGG case selection remains exploratory.','']
 (OUT/'ANALYSIS_REPORT.md').write_text('\n'.join(lines))


def add_notebook_section():
 import nbformat
 p=BENCH/'hallmark_retrieval.ipynb';nb=nbformat.read(p,as_version=4);tag='retrieval-program-attribution'
 nb.cells=[c for c in nb.cells if tag not in c.metadata.get('tags',[])]
 md=nbformat.v4.new_markdown_cell('''## Programs contributing to the retrieved matches

This descriptive analysis explains the frozen BRCA/LUAD/HNSC top-100 hits and selects a contrasting fourth case by maximum mean cosine distance to the other 31 cancer profiles, using all 50 Hallmarks. The fourth case is data-derived, not independent validation. Per-hit audit coverage is recorded in the output table; the [expanded four-cancer identity audit](results/four_cancer_hit_audit/AUDIT_REPORT.md) documents available checks and limitations.

Per-Hallmark raw contributions sum to cosine similarity. Positive contributions can represent shared higher **or lower** predicted scores relative to GTEx targets. Query-specific contributions sum to the query cosine minus average cosine to the other 31 cancer centroids. Neither quantity establishes pathway activation or shared mechanism. Metadata groups are conservative description-based proxies; ambiguous labels are retained.

[Full analysis and limitations](results/three_cancer_program_analysis/ANALYSIS_REPORT.md), [all explained hits](results/three_cancer_program_analysis/annotated_hits_and_specificity.csv), and [all 50 contributions per hit](results/three_cancer_program_analysis/per_hit_hallmark_contributions.csv). Existing retrieval rankings are unchanged.
''')
 code=nbformat.v4.new_code_cell('''PROGRAM = PACKAGE / 'results' / 'three_cancer_program_analysis'
program_qa = json.loads((PROGRAM / 'qa.json').read_text())
assert program_qa['status'] == 'passed'
program_hits = pd.read_csv(PROGRAM / 'annotated_hits_and_specificity.csv')
assert len(program_hits) == 400 and program_hits.groupby('query_cancer').size().eq(100).all()
display(pd.read_csv(PROGRAM / 'case_summary.csv'))
display(pd.read_csv(PROGRAM / 'contrasting_cancer_ranking.csv').head(8))
from IPython.display import Image
for filename in ['selected_hallmark_profiles.png', 'query_specific_program_contributions.png', 'contrasting_cancer_ranking.png']:
    display(Image(filename=str(PROGRAM / filename)))
''')
 for c in [md,code]:c.metadata['tags']=[tag]
 at=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Expression baseline')),len(nb.cells)-1)
 nb.cells[at:at]=[md,code];nbformat.write(nb,p)

if __name__=='__main__':main()
