#!/usr/bin/env python3
"""Retrieve 100 distinct linked-study representatives from cached Hallmark scores."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import argparse,json,re,time,hashlib,requests
import h5py
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from audit_three_cancer_hits import fetch,series_fields,cached_series_paths
from analyze_retrieved_hallmark_programs import metadata_group,style

B=Path(__file__).resolve().parents[1]
A=B/'research_archive/tcga_archs4_state_retrieval'
O=B/'results/study_capped_retrieval_specimen_links'
CASES=['BRCA','LUAD','HNSC','LGG']
CACHE=Path('/tmp/bridge-three-cancer-geo-cache')
GSE=re.compile(r'\bGSE\d+\b')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def reviewed_breast_pair():
 """Conservative specimen link: shared label/header plus identical count arrays.

 Gene identifiers use different namespaces. We verify the complete numeric
 vectors in stored row order, without claiming a separately validated mapping
 between every gene symbol and Entrez ID.
 """
 cache=Path('/tmp/bridge-bc97359-count-file-check');cache.mkdir(exist_ok=True)
 evidence=[];vectors=[]
 for gsm in ['GSM5929673','GSM6559656']:
  url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}_CUAC1437_counts.txt.gz'
  path=cache/f'{gsm}.txt.gz'
  if not path.exists():
   response=requests.get(url,timeout=30);response.raise_for_status();path.write_bytes(response.content)
  frame=pd.read_csv(path,sep='\t',header=None,skiprows=1,names=['gene','count'])
  values=pd.to_numeric(frame['count']).to_numpy(dtype='<i8')
  assert np.array_equal(values,frame['count'].to_numpy()), 'Counts are not exact integers'
  vectors.append(values)
  evidence.append({'gsm':gsm,'url':url,'compressed_file_sha256':sha(path),'count_rows':len(values),'ordered_counts_sha256':hashlib.sha256(values.tobytes()).hexdigest(),'gene_id_namespace':'symbols' if gsm=='GSM5929673' else 'Entrez IDs'})
 assert len(vectors[0])==23191 and np.array_equal(*vectors), 'Known candidate no longer has identical numeric profiles; review before grouping'
 return {'gsm_a':'GSM5929673','gsm_b':'GSM6559656','shared_specimen_label':'BC.97359','shared_count_header_identifier':'CUAC1437_human','rule':'Conservative reviewed specimen link: same specimen identifier plus exactly identical count vectors in stored row order','gene_mapping_limit':'Gene identifier namespaces differ; no exhaustive symbol-to-Entrez mapping is asserted','sources':evidence}

def main(include_sample_links=True):
 O.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 started=time.monotonic()
 def log(s):print(s,flush=True)
 log('Retrieve 100 representatives per cancer from cached scores; no inference. GEO metadata may take 5–15 minutes, depending on cache/network.')
 plan={'queries':CASES,'reference':'Frozen 510709 human ARCHS4 reference; all original training/validation/unseen splits retained',
  'ranking':'Descending raw cosine of frozen 50-Hallmark vectors and original cancer centroids; ties by database matrix_row',
  'eligibility':'Finite nonzero score vector and at least one GSE membership',
  'study_constraint':'One sample per connected component of all-reference co-GSM GSE assignments and explicit GEO SubSeries/SuperSeries relationships discovered from selected GSEs and recursively linked records',
  'selection':'Greedy descending sample ranking, retain first sample from each component until 100; repeat after relationship expansion until stable',
  'not_grouping_on':'Disease, institution, publication, or affiliation links',
  'metadata_categories':'Existing literal metadata rules applied unchanged; not clinical adjudication',
  'limitations':['Not fully independent patients or studies; hidden cross-accession duplicates can remain','Hierarchy not exhaustively fetched for every unselected GSE','Similarity is selection-conditioned; no held-out biological validation','Newly selected hits are not automatically covered by the earlier full sample-identity audit']}
 (O/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 manifest=A/'results/archs4_query_database_manifest.parquet';scorepath=A/'work/archs4_hallmark_scores.float32.npy'
 db=pd.read_parquet(manifest).sort_values('matrix_row').reset_index(drop=True).fillna('')
 assert db.matrix_row.tolist()==list(range(len(db))) and db.gsm.is_unique
 x=np.asarray(np.load(scorepath,mmap_mode='r'),dtype=np.float64)
 q=pd.read_csv(B/'data/tcga_centroid_hallmark_profiles.csv',index_col=0)
 archived_provenance=_load_benchmark_json(A/'results/provenance.json')
 assert list(q.columns)==archived_provenance['hallmarks'], 'Hallmark score column order differs from archived provenance'
 assert x.shape==(len(db),len(q.columns))==(510709,50)
 memberships=[sorted(set(GSE.findall(t))) for t in db.series_id.astype(str)]
 parent={};edge_rows=[]
 def find(g):
  parent.setdefault(g,g)
  if parent[g]!=g:parent[g]=find(parent[g])
  return parent[g]
 def union(a,b,kind,evidence):
  ra,rb=find(a),find(b)
  if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
  edge_rows.append({'gse_a':a,'gse_b':b,'link_type':kind,'evidence':evidence})
 # Co-GSM relationships use the entire frozen reference, not just top hits.
 for gsm,ids in zip(db.gsm,memberships):
  for g in ids:find(g)
  for g in ids[1:]:union(ids[0],g,'same reference GSM',gsm)
 sample_links=[];relation_by_gsm={};h5_path=B.parents[1]/'data/archs4/human_gene_v2.5.h5'
 if include_sample_links:
  # Read metadata only, including endpoints outside the frozen reference so
  # an excluded intermediate GSM cannot hide an explicit reanalysis chain.
  with h5py.File(h5_path,'r') as h:
   sample_meta=h['meta/samples']
   gsm_ids=sample_meta['geo_accession'].asstr()[:]
   series=sample_meta['series_id'].asstr()[:]
   relations=sample_meta['relation'].asstr()[:]
  assert len(gsm_ids)==len(series)==len(relations) and len(set(gsm_ids))==len(gsm_ids)
  gsm_groups={gsm:sorted(set(GSE.findall(s))) for gsm,s in zip(gsm_ids,series)}
  relation_by_gsm=dict(zip(gsm_ids,relations))
  for gsm,relation in zip(gsm_ids,relations):
   for target in re.findall(r'(?:Reanalysis of|Reanaly[sz]ed by):\s*(GSM\d+)',relation,flags=re.I):
    left=gsm_groups[gsm];right=gsm_groups.get(target,[])
    sample_links.append({'gsm_a':gsm,'gsm_b':target,'relationship':'explicit reanalysis','relation_evidence':relation,'gse_a':';'.join(left),'gse_b':';'.join(right),'both_endpoints_available':bool(left and right)})
    for a in left:
     for b in right:union(a,b,'explicit sample reanalysis',f'{gsm} -> {target}: {relation}')
  breast_evidence=reviewed_breast_pair()
  (O/'reviewed_breast_specimen_link.json').write_text(json.dumps(breast_evidence,indent=2)+'\n')
  left=gsm_groups[breast_evidence['gsm_a']];right=gsm_groups[breast_evidence['gsm_b']]
  sample_links.append({'gsm_a':breast_evidence['gsm_a'],'gsm_b':breast_evidence['gsm_b'],'relationship':'reviewed specimen match with identical numeric counts','relation_evidence':breast_evidence['rule'],'gse_a':';'.join(left),'gse_b':';'.join(right),'both_endpoints_available':bool(left and right)})
  for a in left:
   for b in right:union(a,b,'reviewed specimen match with identical numeric counts',json.dumps(breast_evidence))
  pd.DataFrame(sample_links).to_csv(O/'sample_relationship_links.csv',index=False)
  # Freeze metadata evidence via a digest of ordered IDs/memberships/relations,
  # avoiding an expensive hash of the entire expression matrix file.
  digest=hashlib.sha256()
  for gsm,s,relation in zip(gsm_ids,series,relations):
   digest.update(json.dumps([gsm,s,relation],ensure_ascii=False).encode());digest.update(b'\n')
  plan['sample_reanalysis_metadata']={'path':str(h5_path),'fields':['geo_accession','series_id','relation'],'ordered_metadata_sha256':digest.hexdigest(),'records':len(gsm_ids),'explicit_directed_links':len(sample_links)-1}
  plan['reviewed_specimen_link']=breast_evidence
  plan['study_constraint']+='; also union studies connected by explicit ARCHS4 sample-level reanalysis relationships across the complete human H5 metadata'
  (O/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
  log(f'Added {len(sample_links)-1} explicit directed sample-reanalysis links plus one reviewed breast specimen link; no ARCHS4 expression matrix read')
 norms=np.linalg.norm(x,axis=1);eligible=np.isfinite(x).all(1)&(norms>0)&np.array([bool(v) for v in memberships])
 similarities={};orders={}
 for c in CASES:
  v=q.loc[c].to_numpy(float);s=np.full(len(db),-np.inf)
  s[eligible]=(x[eligible]@v)/(norms[eligible]*np.linalg.norm(v))
  similarities[c]=s;orders[c]=np.argsort(-s,kind='stable')
 assert eligible.sum()>100
 def select():
  rows=[]
  for c in CASES:
   seen=set()
   for raw_rank,i in enumerate(orders[c],1):
    if not eligible[i]:continue
    gids={find(g) for g in memberships[i]};assert len(gids)==1
    gid=gids.pop()
    if gid in seen:continue
    seen.add(gid);rows.append({'query_cancer':c,'rank':len(seen),'unconstrained_rank':raw_rank,'archs4_row':int(i),'gsm':db.iloc[i].gsm,'similarity':float(similarities[c][i]),'study_root':gid})
    if len(seen)==100:break
   assert len(seen)==100
  return pd.DataFrame(rows)
 records={};existing=cached_series_paths();fetched=0
 def add_record(g):
  nonlocal fetched
  text,url,origin,error,digest=fetch(g,CACHE,existing)
  fields=series_fields(text)
  records[g]={'gse':g,'geo_url':url,'title':fields.get('title',''),'summary':fields.get('summary',''),'overall_design':fields.get('overall_design',''),'relations':fields.get('relation',''),'pubmed_ids':fields.get('pubmed_id',''),'record_origin':origin,'record_sha256':digest,'fetch_error':error}
  if error:raise RuntimeError(f'Cannot verify selected study relationships: {g}: {error}')
  for linked in re.findall(r'(?:SubSeries|SuperSeries) of:\s*(GSE\d+)',fields.get('relation','')):
   union(g,linked,'GEO SubSeries/SuperSeries',fields['relation'])
  fetched+=1
  if fetched%10==0:
   elapsed=time.monotonic()-started;log(f'GEO records {fetched}; elapsed {elapsed:.0f}s; {fetched/max(elapsed,1):.2f} records/s; remaining count adaptive as linked studies are checked')
 # Cached prior audited relationships are evidence too, including groups absent from selected panel.
 oldstudies=pd.read_csv(B/'results/four_cancer_hit_audit/geo_studies.csv').fillna('')
 for r in oldstudies.itertuples():
  for g in re.findall(r'(?:SubSeries|SuperSeries) of:\s*(GSE\d+)',r.relations):union(r.gse,g,'prior saved GEO SubSeries/SuperSeries',r.relations)
 for iteration in range(1,31):
  selected=select()
  pending={g for i in selected.archs4_row for g in memberships[i] if g not in records}
  # Fetch recursively related series in each selected component, including unseen parents.
  while True:
   selected_roots={find(g) for i in selected.archs4_row for g in memberships[i]}
   pending.update(g for g in list(parent) if find(g) in selected_roots and g not in records)
   if not pending:break
   todo=sorted(pending,key=lambda z:int(z[3:]));pending=set()
   log(f'Relationship pass {iteration}: checking {len(todo)} GEO series records')
   for g in todo:add_record(g)
  revised=select()
  if revised[['query_cancer','gsm']].equals(selected[['query_cancer','gsm']]):
   selected=revised;break
 else:raise RuntimeError('Study relationship selection failed to stabilize')
 log(f'Selection stabilized after {iteration} passes, {len(records)} GEO series records checked')
 components={}
 for g in parent:components.setdefault(find(g),[]).append(g)
 group_id={root:'SG_'+min(nodes,key=lambda z:int(z[3:])) for root,nodes in components.items()}
 selected['study_group_id']=selected.study_root.map(group_id)
 selected['component_gse_accessions']=selected.study_root.map(lambda root:';'.join(sorted(components[root],key=lambda z:int(z[3:]))))
 selected=selected.drop(columns='study_root')
 meta_path=B.parents[1]/'data/manifests/archs4_sample_metadata_v2.5.parquet'
 meta=pd.read_parquet(meta_path).fillna('')
 # Frozen memberships control selection; contemporary metadata is kept separately for auditing.
 selected=selected.merge(db.drop(columns='gsm').rename(columns={'matrix_row':'archs4_row'}),on='archs4_row',validate='many_to_one',sort=False)
 selected=selected.merge(meta.rename(columns={'series_id':'metadata_series_id'}),on='gsm',validate='many_to_one',sort=False)
 if include_sample_links:
  selected['archs4_sample_relation']=selected.gsm.map(relation_by_gsm)
  assert selected.archs4_sample_relation.notna().all()
 assert len(selected)==400
 assert selected.title.notna().all() and selected.source_name_ch1.notna().all(), 'Missing canonical sample metadata'
 rules=selected.apply(metadata_group,axis=1)
 selected['metadata_group']=[r[0] for r in rules];selected['metadata_group_rule']=[r[1] for r in rules]
 audit=pd.read_csv(B/'results/four_cancer_hit_audit/all_hits.csv').fillna('')
 selected['covered_by_previous_identity_audit']=selected.gsm.isin(audit.gsm)
 selected['identity_audit_status']=np.where(selected.covered_by_previous_identity_audit,'Included in earlier saved-hit audit; independence not proven','Not covered by earlier full sample identity audit')
 selected['gsm_url']=selected.gsm.map(lambda g:f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={g}')
 # Nonexclusive literal tags supplement the conservative cancer labels without
 # treating a study-level disease description as the retrieved sample diagnosis.
 patterns={'neural_context':r'brain|neural|neuron|cortex|cortical|forebrain|cerebr|glioma|astrocyt|oligodend|glioblast|\bgbm\b',
  'squamous':r'squamous','organoid':r'organoid','xenograft':r'xenograft|\bpdx\b|\bpdox\b',
  'lung':r'lung|\bnsclc\b|\bluad\b','breast':r'breast|mammary','normal_or_healthy':r'\bnormal\b|\bhealthy\b'}
 sample_text=selected[['title','source_name_ch1','characteristics_ch1']].fillna('').agg(' '.join,axis=1).str.lower()
 tagrows=[]
 for tag,pattern in patterns.items():
  selected['metadata_tag_'+tag]=sample_text.str.contains(pattern,regex=True)
  for c in CASES:
   n=int(selected.loc[selected.query_cancer.eq(c),'metadata_tag_'+tag].sum())
   tagrows.append({'query_cancer':c,'tag':tag,'sample_count':n,'denominator':100,'pattern':pattern,'source':'Saved sample title, source and characteristics; no study text'})
 pd.DataFrame(tagrows).to_csv(O/'literal_metadata_tags.csv',index=False)
 profiles=[];comparison=[]
 for c in CASES:
  z=selected[selected.query_cancer.eq(c)].sort_values('rank')
  assert len(z)==z.gsm.nunique()==z.study_group_id.nunique()==100
  assert z.similarity.is_monotonic_decreasing
  assert not any(set(GSE.findall(a))&set(GSE.findall(b)) for j,a in enumerate(z.series_id) for b in z.series_id.iloc[j+1:])
  selected.loc[z.index,'study_weight']=.01
  old=audit[audit.query_cancer.eq(c)].sort_values('rank')
  oldprofile=x[old.archs4_row.to_numpy(int)].mean(0);newprofile=x[z.archs4_row.to_numpy(int)].mean(0);query=q.loc[c].to_numpy(float)
  for label,profile in [('original_top100',oldprofile),('one_per_study_top100',newprofile)]:
   profiles.append({'query_cancer':c,'panel':label,**dict(zip(q.columns,profile))})
   comparison.append({'query_cancer':c,'panel':label,'pearson':pearsonr(query,profile).statistic,'spearman':spearmanr(query,profile).statistic,'cosine':query@profile/(np.linalg.norm(query)*np.linalg.norm(profile)),'mean_hit_cosine':float((old if label=='original_top100' else z).similarity.mean()),'minimum_hit_cosine':float((old if label=='original_top100' else z).similarity.min()),'hits_shared_with_original':len(set(z.gsm)&set(old.gsm)),'maximum_unconstrained_rank':100 if label=='original_top100' else int(z.unconstrained_rank.max())})
  z.to_csv(O/f'{c}_hits.csv',index=False)
 selected.to_csv(O/'all_hits.csv',index=False)
 if include_sample_links:
  previous_path=B/'results/study_capped_retrieval/all_hits.csv'
  previous=pd.read_csv(previous_path)
  changes=[]
  for cancer in CASES:
   old=previous[previous.query_cancer.eq(cancer)];new=selected[selected.query_cancer.eq(cancer)]
   for change,part in [('removed',old[~old.gsm.isin(new.gsm)]),('added',new[~new.gsm.isin(old.gsm)])]:
    for r in part.itertuples():changes.append({'query_cancer':cancer,'change':change,'gsm':r.gsm,'rank_in_own_panel':r.rank,'series_id':r.series_id,'title':r.title})
  pd.DataFrame(changes,columns=['query_cancer','change','gsm','rank_in_own_panel','series_id','title']).to_csv(O/'changes_from_study_links_only.csv',index=False)
  link_conflicts=[]
  for cancer,z in selected.groupby('query_cancer'):
   present=set(z.gsm)
   for link in sample_links:
    if link['gsm_a']!=link['gsm_b'] and {link['gsm_a'],link['gsm_b']}<=present:link_conflicts.append((cancer,link))
  assert not link_conflicts, 'Explicit reanalysis pair remains in selected panel'
 pd.DataFrame(records.values()).sort_values('gse').to_csv(O/'geo_studies.csv',index=False)
 pd.DataFrame(edge_rows).drop_duplicates().to_csv(O/'study_group_link_evidence.csv',index=False)
 pd.DataFrame([{'gse':g,'study_group_id':group_id[find(g)]} for g in sorted(parent)]).to_csv(O/'all_reference_gse_to_group.csv',index=False)
 pd.DataFrame(profiles).to_csv(O/'aggregate_hallmark_profiles.csv',index=False)
 comparison=pd.DataFrame(comparison);comparison.to_csv(O/'profile_comparison.csv',index=False)
 pd.DataFrame(x[selected.archs4_row],columns=q.columns).assign(query_cancer=selected.query_cancer.to_numpy(),gsm=selected.gsm.to_numpy()).to_csv(O/'retrieved_hallmark_scores.csv',index=False)
 categories=selected.groupby(['query_cancer','metadata_group']).size().rename('sample_count').reset_index();categories.to_csv(O/'metadata_category_summary.csv',index=False)
 studyrows=[]
 for r in selected.itertuples():
  gs=GSE.findall(r.series_id)
  studyrows.append({'query_cancer':r.query_cancer,'rank':r.rank,'gsm':r.gsm,'study_group_id':r.study_group_id,'series_id':r.series_id,'metadata_group':r.metadata_group,'sample_title':r.title,'sample_source':r.source_name_ch1,'sample_characteristics':r.characteristics_ch1,'study_titles':' | '.join(f'{g}: {records[g]["title"]}' for g in gs),'study_summaries':' | '.join(f'{g}: {records[g]["summary"]}' for g in gs),'study_designs':' | '.join(f'{g}: {records[g]["overall_design"]}' for g in gs),'study_urls':' | '.join(records[g]['geo_url'] for g in gs)})
 pd.DataFrame(studyrows).to_csv(O/'study_metadata_inventory.csv',index=False)
 style();columns=q.var().sort_values(ascending=False).index
 plot=[];labels=[]
 pp=pd.DataFrame(profiles)
 for c in CASES:
  plot.append(q.loc[c,columns].to_numpy());labels.append(c+' query')
  for panel,label in [('original_top100','Original top-100'),('one_per_study_top100','100 study groups')]:
   plot.append(pp[pp.query_cancer.eq(c)&pp.panel.eq(panel)][columns].iloc[0].to_numpy());labels.append(c+' '+label)
 plot=np.asarray(plot);v=np.percentile(abs(plot),98)
 pd.DataFrame(plot,index=labels,columns=columns).to_csv(O/'heatmap_values.csv')
 fig,ax=plt.subplots(figsize=(183/25.4,7.1));fig.subplots_adjust(left=.31,right=.89,bottom=.38,top=.93)
 im=ax.imshow(plot,aspect='auto',cmap='RdBu_r',vmin=-v,vmax=v,interpolation='nearest')
 ax.set_yticks(range(len(labels)),labels=labels);ax.set_xticks(range(50),labels=[s.replace('HALLMARK_','').replace('_',' ').title() for s in columns],rotation=90);ax.tick_params(length=0,pad=3)
 for y in [2.5,5.5,8.5]:ax.axhline(y,color='black',lw=.6)
 ax.set_title('Hallmark retrieval across 100 distinct study groups',pad=12)
 cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.02);cb.set_label('Predicted Hallmark score (GTEx target units)')
 for ext in ['png','pdf','svg']:fig.savefig(O/f'study_capped_hallmark_profiles.{ext}',dpi=600)
 plt.close(fig)
 lines=['# One retrieved sample per linked study group','',
 'A new full-reference search selects 100 samples from 100 distinct linked study groups per cancer. Original panels and scores are preserved.','',
 '## Protocol','',
 '- Rank all eligible samples in the frozen 510,709-sample human reference by raw cosine to each original 50-Hallmark cancer-centroid vector.',
 '- Combine GSEs sharing any reference GSM and explicit GEO parent/subseries relations. Check selected components recursively and repeat selection until stable. Affiliation alone is not a grouping rule.',
 '- Scan descending similarity; retain only the highest-ranked sample per group until 100 groups are represented. Ties follow frozen reference row order.',
 '- Average 100 unnormalized Hallmark score vectors with equal weights; compare with the same query and original top-100 mean across 50 coordinates.','',
 '## Profile agreement','',
 '| Query | Original Spearman | 100-study Spearman | Hits retained from original | Deepest original rank |','|---|---:|---:|---:|---:|']
 if include_sample_links:
  lines.insert(9,'- Also merge studies linked by explicit sample reanalysis statements in the original ARCHS4 H5 metadata. The reviewed BC.97359 pair is conservatively linked using its shared specimen ID/header and identical complete numeric count arrays in stored row order; source URLs and hashes are exported. Informal labels alone are not a grouping rule.')
 for c in CASES:
  old=comparison[comparison.query_cancer.eq(c)&comparison.panel.eq('original_top100')].iloc[0];new=comparison[comparison.query_cancer.eq(c)&comparison.panel.eq('one_per_study_top100')].iloc[0]
  lines.append(f'| {c} | {old.spearman:.6f} | {new.spearman:.6f} | {new.hits_shared_with_original} | {new.maximum_unconstrained_rank} |')
 lines+=['','## Metadata categories','', '| Query | Same-cancer-associated | Other cancer | Nonmalignant/experimental | Related/ambiguous |','|---|---:|---:|---:|---:|']
 for c in CASES:
  counts=selected[selected.query_cancer.eq(c)].metadata_group.value_counts()
  lines.append('| '+c+' | '+' | '.join(str(counts.get(k,0)) for k in ['same-cancer-associated','other-cancer-associated','nonmalignant/experimental','related/ambiguous'])+' |')
 lines+=['','Categories use unchanged literal sample-title/source/characteristic rules. They are screening labels, not pathology adjudication; unresolved descriptions remain ambiguous. Study titles describe the complete source study, not necessarily the retrieved specimen.','',
 '## Additional literal metadata observations','',
 'Tags below are nonexclusive matches in sample titles, sources and characteristics; they are not verified diagnoses or counts of untreated patient tumors. A normal-label match may occur in a descriptive comparison rather than denote normal tissue. Exact patterns and per-hit flags are exported.', '',
 '| Query | Breast/mammary | Lung/NSCLC/LUAD | Squamous | Neural context | Organoid | Xenograft/PDX/PDOX |',
 '|---|---:|---:|---:|---:|---:|---:|']
 tags=pd.DataFrame(tagrows).pivot(index='query_cancer',columns='tag',values='sample_count')
 for c in CASES:
  lines.append('| '+c+' | '+' | '.join(str(tags.loc[c,k]) for k in ['breast','lung','squamous','neural_context','organoid','xenograft'])+' |')
 lines+=['',
 '- BRCA includes breast-associated material and other cancers, with xenograft/PDX labels among the returned specimens; the panel is not exclusively primary breast tumors.',
 '- LUAD includes lung-associated samples and other tissue contexts. Explicit adenocarcinoma labels are less common than broad lung/NSCLC labels; unresolved histology should not be inferred.',
 '- HNSC includes squamous-labeled samples across sites, consistent with cross-organ profile similarity, without establishing a shared causal mechanism.',
 '- LGG includes neural tissue and experimental models as well as glioma-associated specimens. Normal brain, neuronal and cortical-organoid examples make lineage/context similarity an important alternative to cancer-specific retrieval.', '',
 'Illustrative examples are selected at fixed panel ranks, not on a subsequent biological assay:', '']
 for cancer,rank in [('LGG',10),('LGG',25),('LGG',50),('LGG',100),('BRCA',100),('HNSC',50)]:
  r=selected[selected.query_cancer.eq(cancer)&selected['rank'].eq(rank)].iloc[0]
  lines.append(f'- {cancer} rank {rank}, {r.gsm} ({r.series_id}): title **{r.title}**; source **{r.source_name_ch1}**.')
 lines+=['',
 '## Limits','',
 '- More study diversity necessarily reaches lower-ranked samples. Profile agreement remains selection-conditioned and is not an independent test of biology.',
 '- Groups are operational GSE components, not proven independent patient cohorts. Different GSEs can contain repeated material. No raw-sequence or genotype deduplication was performed.',
 '- Relationships are verified for selected components, not exhaustively downloaded for every unselected GEO series; undisclosed or unobserved links may remain.',
 '- The original training/validation/unseen reference mixture is retained. This is not an unseen-study-only benchmark.',
 '- New hits do not inherit the earlier identity audit. The per-hit coverage flag identifies previously audited GSMs; all other hits need the equivalent full identity audit before claims excluding query self-retrieval.',
 '- Scores predict GTEx-standardized rank-mean targets, not pathway activation, probabilities, or measured enrichment.','',
 '## Files','',
 '- `all_hits.csv`, cancer-specific hit files: frozen ranks, unconstrained ranks, GSM/GSE/group, scores, sample metadata, split and prior-audit coverage.',
 '- `study_metadata_inventory.csv`: one row per selected sample/study group with GEO study descriptions and sample metadata.',
 '- `geo_studies.csv`, `study_group_link_evidence.csv`, `all_reference_gse_to_group.csv`: relationship evidence and grouping.',
 '- `profile_comparison.csv`, `aggregate_hallmark_profiles.csv`, `retrieved_hallmark_scores.csv`, `heatmap_values.csv`: exact numerical results.',
 '- `analysis_plan.json`, `provenance.json`, `qa.json`: protocol, input hashes and invariants.']
 (O/'ANALYSIS_REPORT.md').write_text('\n'.join(lines)+'\n')
 if (O/'metadata_review/METADATA_REVIEW.md').exists():
  report=O/'ANALYSIS_REPORT.md';text=report.read_text();heading,body=text.split('\n',1)
  report.write_text(heading+'\n\n> Metadata update: The keyword-screen counts below are historical and contain known errors. Use [the source-reviewed breakdown](metadata_review/METADATA_REVIEW.md) for current annotations. Retrieval ranks and scores are unchanged.\n\n'+body.lstrip('\n'))
 if include_sample_links:
  with (O/'ANALYSIS_REPORT.md').open('a') as f:
   f.write('\n## Reanalysis correction and remaining flags\n\n')
   f.write('This corrected protocol preserves the earlier study-links-only panel under `results/study_capped_retrieval/`. `changes_from_study_links_only.csv` lists every removed and added hit. Explicit ARCHS4 relationships are saved in `sample_relationship_links.csv`; their metadata digest is in `analysis_plan.json`. No selected query panel contains both endpoints of a recorded reanalysis link.\n\n')
   for cancer in CASES:
    z=selected[selected.query_cancer.eq(cancer)]
    f.write(f'- {cancer}: '+', '.join(f'{kind} {sum(r["query_cancer"]==cancer and r["change"]==kind for r in changes)}' for kind in ['removed','added'])+' hits relative to the previous panel.\n')
   f.write('\nBC.97359 (GSM5929673/GSM6559656) is conservatively linked following direct inspection of the two GEO count files: shared specimen ID/header and all 23,191 numeric count entries identical in stored row order. Files use different gene-ID namespaces; exhaustive symbol-to-Entrez mapping was not performed. The files, hashes and verification rule are documented in `reviewed_breast_specimen_link.json`. Only one member of this pair may enter a query panel. Other hidden cross-accession duplicates can remain.\n')
 inputs=[manifest,scorepath,A/'results/provenance.json',B/'data/tcga_centroid_hallmark_profiles.csv',meta_path,B/'results/four_cancer_hit_audit/all_hits.csv',B/'results/four_cancer_hit_audit/geo_studies.csv']
 (O/'provenance.json').write_text(json.dumps({'inputs_sha256':{str(p):sha(p) for p in inputs},'script_sha256':sha(__file__),'score_column_order':list(q.columns),'selection_passes':iteration,'geo_records_checked':len(records),'elapsed_seconds':time.monotonic()-started,'excluded_missing_GSE_or_invalid_vectors':int((~eligible).sum())},indent=2)+'\n')
 (O/'qa.json').write_text(json.dumps({'status':'passed','queries':CASES,'hits_per_query':100,'unique_groups_per_query':selected.groupby('query_cancer').study_group_id.nunique().to_dict(),'unique_gsm_per_query':selected.groupby('query_cancer').gsm.nunique().to_dict(),'selected_series_relationship_records_complete':True,'selection_stable_after_relationship_expansion':True,'deterministic_ranking_and_ties':True,'old_results_overwritten':False,'new_identity_audit_performed':False,'sample_relationship_links_checked':len(sample_links),'selected_sample_relationship_conflicts':0 if include_sample_links else None,'reviewed_breast_count_files_checked':include_sample_links},indent=2)+'\n')
 # Notebook section reads only these compact cached outputs.
 path=B/'hallmark_retrieval.ipynb';nb=nbformat.read(path,as_version=4);tag='study-capped-retrieval'
 nb.cells=[c for c in nb.cells if tag not in c.get('metadata',{}).get('tags',[])]
 md=nbformat.v4.new_markdown_cell('## Retrieval from 100 distinct study groups\n\nEach cancer query retrieves 100 samples, taking only the highest-ranked sample per linked GEO study group from the complete cached human reference. Related GSEs are grouped using shared GSM membership and explicit parent/subseries relationships. The original rankings are preserved separately. Broader study coverage requires reaching lower similarity ranks; profile correlations remain selection-conditioned. Metadata categories are literal screening labels, and newly retrieved samples require their own identity audit. These groups are not guaranteed independent patients.');md.metadata['tags']=[tag]
 if include_sample_links:
  md.source+=' Explicit sample-level reanalysis links from the original ARCHS4 H5 also join study groups. The reviewed BC.97359 pair is conservatively linked using the shared specimen identifier and identical complete numeric count arrays in the GEO count files. Informal specimen names alone are not a grouping rule. The previous study-links-only panel is retained separately.'
 code=nbformat.v4.new_code_cell(f"study_capped = Path({str(O.relative_to(B))!r})\ndisplay(pd.read_csv(study_capped / 'profile_comparison.csv').round(4))\nprint('Metadata keyword labels are provisional; use metadata_review/METADATA_REVIEW.md and the reviewed metadata section when available.')\nfrom IPython.display import Image\ndisplay(Image(filename=str(study_capped / 'study_capped_hallmark_profiles.png')))\nassert json.loads((study_capped / 'qa.json').read_text())['status'] == 'passed'");code.metadata['tags']=[tag]
 insertion=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Expression baseline')),len(nb.cells))
 nb.cells[insertion:insertion]=[md,code];nbformat.write(nb,path)
 log(comparison.to_string(index=False));log(categories.to_string(index=False));log('Complete. Original panels preserved.')

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output-dir',type=Path,default=O)
 parser.add_argument('--legacy-study-links-only',action='store_true',help='Reproduce the previous grouping without sample-reanalysis relationships')
 args=parser.parse_args();O=args.output_dir.resolve()
 if not args.legacy_study_links_only and O==(B/'results/study_capped_retrieval').resolve():
  parser.error('Use a separate output directory for the corrected protocol; preserve prior study-links-only results')
 main(include_sample_links=not args.legacy_study_links_only)
