#!/usr/bin/env python3
"""Zero-shot human LGG -> mouse-only 100-linked-study Hallmark retrieval."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,importlib.util,json,re,time
import h5py,numpy as np,pandas as pd
from scipy.stats import pearsonr,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collect_retrieved_hit_metadata import geo_record
from analyze_retrieved_hallmark_programs import style

B=Path(__file__).resolve().parents[1];REPO=B.parents[1]
O=B/'results/mouse_lgg_verified_study_retrieval'
DEFAULT_CACHE=_external_asset('benchmarks/hallmark_state_retrieval')
GSE=re.compile(r'\bGSE\d+\b')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def ordered_hash(values):
 h=hashlib.sha256()
 for v in values:h.update((str(v)+'\n').encode())
 return h.hexdigest()

def main(args):
 O.mkdir(parents=True,exist_ok=True);args.geo_cache.mkdir(parents=True,exist_ok=True)
 started=time.monotonic();cases=args.cancers
 def log(s):print(s,flush=True)
 log(f'Mouse retrieval for {cases} from cached scores/embeddings only; no training/backbone inference. Metadata checks may take 3–10 minutes.')
 scorepath=args.cache_root/'work/archs4_multispecies/mouse_hallmark_signatures.float32.npy'
 manifest=args.cache_root/'results/archs4_multispecies/mouse_sample_metadata.parquet'
 atlasprov=args.cache_root/'results/archs4_multispecies/atlas_provenance.json'
 assert scorepath.exists() and manifest.exists() and atlasprov.exists(),'Pass --cache-root pointing to the frozen multispecies cache'
 headpath=B/'research_archive/tcga_archs4_state_retrieval/references/hallmark_state_retrieval_agent/frozen/frozen_gtex_hallmark_probe.npz'
 head=np.load(headpath,allow_pickle=False);prov=_load_benchmark_json(atlasprov)
 assert prov['probe_sha256']==sha(headpath)
 embedpath=_external_asset('embeddings/archs4/embedding_manifest.json')
 assert prov['embedding_manifest_sha256']==sha(embedpath)
 spec=_load_benchmark_json(embedpath)
 db=pd.read_parquet(manifest).sort_values('species_reference_row').reset_index(drop=True)
 assert len(db)==429746 and db.species_reference_row.tolist()==list(range(len(db)))
 assert db.gsm.is_unique and db.species.eq('mouse').all() and db.organism_ch1.eq('Mus musculus').all()
 loc=pd.read_parquet(_external_asset('embeddings/archs4/sample_locations.parquet'))
 expected=loc[loc.species_id.eq(1)].sort_values('global_index')
 assert expected.global_index.tolist()==db.global_index.tolist() and expected.geo_accession.tolist()==db.gsm.tolist()
 scores=np.load(scorepath,mmap_mode='r');assert scores.shape==(429746,50) and scores.dtype==np.float32 and np.isfinite(scores).all()
 querypath=B/'data/tcga_centroid_hallmark_profiles.csv';queries=pd.read_csv(querypath,index_col=0)
 assert queries.columns.tolist()==head['hallmarks'].astype(str).tolist()
 query_vectors={c:queries.loc[c].to_numpy(float) for c in cases}
 assert all(np.isfinite(v).all() and np.linalg.norm(v)>0 for v in query_vectors.values())
 query_manifest_path=B/'research_archive/tcga_archs4_state_retrieval/results/tcga_query_manifest.parquet'
 query_score_path=B/'research_archive/tcga_archs4_state_retrieval/work/tcga_hallmark_scores.float32.npy'
 query_manifest=pd.read_parquet(query_manifest_path).sort_values('matrix_row')
 query_subset=query_manifest[query_manifest.cohort.isin(cases)]
 assert query_subset.patient_id.is_unique
 query_scores=np.load(query_score_path,mmap_mode='r')
 for c in cases:
  part=query_subset[query_subset.cohort.eq(c)]
  assert len(part)>0
  assert np.allclose(query_scores[part.matrix_row.to_numpy(int)].mean(0),query_vectors[c],rtol=1e-6,atol=1e-6)
  part.to_csv(O/f'human_{c.lower()}_query_manifest.csv',index=False)
 query_subset.to_csv(O/'human_query_manifest.csv',index=False)
 # Reuse the original standard frozen-head implementation for numerical parity.
 helper=REPO/'benchmarks/hallmark_retrieval/pipeline/run_benchmark.py'
 module_spec=importlib.util.spec_from_file_location('frozen_hallmark_mouse_check',helper)
 module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
 mm=np.memmap(_external_asset('embeddings/archs4/sample_embeddings.float16.mmap'),mode='r',dtype=spec['embedding_dtype'],shape=(spec['total_samples'],512))
 sample_rows=np.unique(np.linspace(0,len(db)-1,128,dtype=int))
 predicted=module.apply_probe(np.asarray(mm[db.iloc[sample_rows].global_index.to_numpy(int)],np.float32),head)
 max_difference=float(np.abs(predicted-scores[sample_rows]).max())
 assert np.allclose(predicted,scores[sample_rows],atol=3e-5,rtol=2e-6),max_difference
 # The manifest is a frozen input, hashed in provenance. No duplicate large
 # embedding/score arrays are generated or copied into this benchmark.
 plan={'queries':cases,'query':'Original pooled TCGA cancer centroids; unchanged human queries','human_query_patients':query_subset.groupby('cohort').size().to_dict(),'query_mean_reproduced_from_saved_scores':True,'reference_samples':len(db),'species_filter':'Frozen mouse species_id=1 and Mus musculus tags; exclude reviewed human-origin provenance conflicts',
 'ranking':'Descending raw cosine in original 50 predicted Hallmark coordinates; ties by frozen species_reference_row',
 'study_constraint':'One highest-ranked sample per connected GSE component: co-assigned GSMs, explicit sample reanalysis, recursively checked selected GEO SubSeries/SuperSeries relationships',
 'selection':'Scan all mouse samples until 100 distinct groups; do not select on diagnosis, genotype, tissue or similarity outcome',
 'score_semantics':'Zero-shot mouse predictions from human GTEx-trained frozen Ridge head; not validated mouse pathway activation, diagnostic probabilities or enrichment scores',
 'preprocessing':prov['preprocessing'],'training_exposure':'Original train/validation/unseen mixture retained; not an unseen-study-only evaluation',
 'source_manifest':str(manifest),'source_manifest_sha256':sha(manifest),'reference_ordered_gsm_sha256':ordered_hash(db.gsm),'reference_ordered_global_index_sha256':ordered_hash(db.global_index),
 'head_parity_validation_rows':sample_rows.tolist(),'head_parity_max_abs_difference':max_difference}
 (O/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 pd.DataFrame([{'query_cancer':c,**queries.loc[c].to_dict()} for c in cases]).to_csv(O/'frozen_query_profile.csv',index=False)
 parent={};edges=[]
 def find(g):
  parent.setdefault(g,g)
  if parent[g]!=g:parent[g]=find(parent[g])
  return parent[g]
 def union(a,b,kind,evidence):
  x,y=find(a),find(b)
  if x!=y:parent[max(x,y)]=min(x,y)
  edges.append({'gse_a':a,'gse_b':b,'link_type':kind,'evidence':evidence})
 memberships=[sorted(set(GSE.findall(str(v)))) for v in db.series_id]
 for gsm,ids in zip(db.gsm,memberships):
  for g in ids:find(g)
  for g in ids[1:]:union(ids[0],g,'same mouse-reference GSM',gsm)
 h5path=_external_asset('data/archs4/mouse_gene_v2.5.h5')
 with h5py.File(h5path,'r') as h:
  m=h['meta/samples'];ids=m['geo_accession'].asstr()[:];series=m['series_id'].asstr()[:];relations=m['relation'].asstr()[:]
 gsm_gses={gsm:sorted(set(GSE.findall(s))) for gsm,s in zip(ids,series)}
 links=[];digest=hashlib.sha256()
 for gsm,s,relation in zip(ids,series,relations):
  digest.update(json.dumps([gsm,s,relation],ensure_ascii=False).encode());digest.update(b'\n')
  for target in re.findall(r'(?:Reanalysis of|Reanaly[sz]ed by):\s*(GSM\d+)',relation,flags=re.I):
   left=gsm_gses[gsm];right=gsm_gses.get(target,[])
   links.append({'gsm_a':gsm,'gsm_b':target,'relation':relation,'gse_a':';'.join(left),'gse_b':';'.join(right),'endpoints_available':bool(left and right)})
   for a in left:
    for b in right:union(a,b,'explicit mouse sample reanalysis',f'{gsm} -> {target}: {relation}')
 pd.DataFrame(links,columns=['gsm_a','gsm_b','relation','gse_a','gse_b','endpoints_available']).to_csv(O/'sample_reanalysis_links.csv',index=False)
 excluded_gses=set(args.exclude_gse)
 species_conflict=np.array([bool(set(ids)&excluded_gses) for ids in memberships])
 conflict_evidence={'excluded_gses':sorted(excluded_gses),'rule':'Conservative exclusion of human-origin provenance conflicts despite recorded Mus musculus tags','known_evidence':{'GSE208349':{'flagged_gsm':'GSM6341683','sample_description':'20210513_RNAseq_hg38_n8.gene_count_matrix','study_design':'Tmem from 4 donors stimulated and sorted; summary describes humanized mice and patient specimens','reason':'Selected donor PBMC sample and hg38 processing indicate human-cell origin; mouse species tag is not sufficient'}},'source_cache_sha256':{g:sha(args.geo_cache/f'{g}.txt') for g in ['GSE208349','GSM6341683'] if (args.geo_cache/f'{g}.txt').exists()},'excluded_reference_rows':int(species_conflict.sum())}
 (O/'species_exclusion_evidence.json').write_text(json.dumps(conflict_evidence,indent=2)+'\n')
 db.loc[species_conflict,['species_reference_row','global_index','gsm','series_id','organism_ch1']].to_csv(O/'excluded_species_conflict_samples.csv',index=False)
 x=np.asarray(scores,dtype=np.float64);norm=np.linalg.norm(x,axis=1);eligible=(norm>0)&np.array([bool(g) for g in memberships])&~species_conflict
 plan['reviewed_species_exclusions']=conflict_evidence
 (O/'analysis_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 similarities={};orders={}
 for c,q in query_vectors.items():
  sim=np.full(len(db),-np.inf);sim[eligible]=(x[eligible]@q)/(norm[eligible]*np.linalg.norm(q))
  similarities[c]=sim;orders[c]=np.argsort(-sim,kind='stable')
 def select():
  selected=[]
  for c in cases:
   seen=set()
   for raw_rank,i in enumerate(orders[c],1):
    if not eligible[i]:continue
    group={find(g) for g in memberships[i]};assert len(group)==1
    root=group.pop()
    if root in seen:continue
    seen.add(root);selected.append({'query_cancer':c,'rank':len(seen),'unconstrained_rank':raw_rank,'archs4_row':int(i),'gsm':db.iloc[i].gsm,'similarity':float(similarities[c][i]),'root':root})
    if len(seen)==100:break
   assert len(seen)==100,'Insufficient distinct mouse studies'
  return pd.DataFrame(selected)
 records={};attempts=0
 for iteration in range(1,31):
  selected=select()
  while True:
   roots={find(g) for i in selected.archs4_row for g in memberships[i]}
   todo=sorted({g for g in list(parent) if find(g) in roots and g not in records},key=lambda g:int(g[3:]))
   if not todo:break
   log(f'Hierarchy pass {iteration}: {len(todo)} GEO series records to check')
   for g in todo:
    record=geo_record(g,args.geo_cache);assert not record['fetch_error'],(g,record['fetch_error']);records[g]=record
    for relation in record['fields'].get('relation',[]):
     for target in re.findall(r'(?:SubSeries|SuperSeries) of:\s*(GSE\d+)',relation):union(g,target,'explicit GEO SubSeries/SuperSeries',relation)
    attempts+=1
    if attempts%20==0:
     elapsed=time.monotonic()-started;log(f'GEO series {attempts}; elapsed {elapsed:.0f}s; rate {attempts/max(elapsed,.001):.2f}/s; remaining hierarchy count adaptive')
  revised=select()
  if revised.gsm.tolist()==selected.gsm.tolist():selected=revised;break
 else:raise RuntimeError('Mouse study grouping failed to stabilize')
 components={}
 for g in parent:components.setdefault(find(g),[]).append(g)
 groups={root:'SG_'+min(nodes,key=lambda s:int(s[3:])) for root,nodes in components.items()}
 selected['study_group_id']=selected.root.map(groups)
 selected['component_gse_accessions']=selected.root.map(lambda root:';'.join(sorted(components[root],key=lambda g:int(g[3:]))))
 selected=selected.drop(columns='root')
 selected=selected.merge(db.drop(columns=['gse_candidates','sample_id'],errors='ignore').rename(columns={'species_reference_row':'archs4_row'}),on=['archs4_row','gsm'],validate='many_to_one',sort=False)
 assert len(selected)==100*len(cases)
 for c,z in selected.groupby('query_cancer'):
  assert len(z)==z.gsm.nunique()==z.study_group_id.nunique()==100
 assert selected.organism_ch1.eq('Mus musculus').all() and selected.species.eq('mouse').all()
 assert not set(selected.gsm)&set(pd.read_csv(B/'results/study_capped_retrieval_specimen_links/all_hits.csv').gsm)
 for c,z in selected.groupby('query_cancer'):
  for link in links:assert link['gsm_a']==link['gsm_b'] or not {link['gsm_a'],link['gsm_b']}<=set(z.gsm)
 # Freeze exact selected manifest before metadata interpretation or review.
 selected.to_csv(O/'all_hits.csv',index=False)
 for c,z in selected.groupby('query_cancer'):z.to_csv(O/f'{c}_hits.csv',index=False)
 selected[['query_cancer','rank','gsm','global_index','series_id','study_group_id','species']].to_csv(O/'frozen_selected_manifest.csv',index=False)
 pd.DataFrame([{'gse':g,'study_group_id':groups[find(g)]} for g in sorted(parent)]).to_csv(O/'gse_to_study_groups.csv',index=False)
 pd.DataFrame(edges).drop_duplicates().to_csv(O/'study_group_link_evidence.csv',index=False)
 with (O/'checked_geo_studies.jsonl').open('w') as f:
  for record in records.values():f.write(json.dumps(record,ensure_ascii=False)+'\n')
 values=x[selected.archs4_row.to_numpy(int)]
 pd.DataFrame(values,columns=queries.columns).assign(query_cancer=selected.query_cancer.to_numpy(),gsm=selected.gsm.to_numpy()).to_csv(O/'retrieved_hallmark_scores.csv',index=False)
 human=pd.read_csv(B/'results/study_capped_retrieval_specimen_links/aggregate_hallmark_profiles.csv')
 profile_rows=[];comparisons=[];retrieval_rows=[];plot_rows=[];plot_labels=[]
 for c in cases:
  q=query_vectors[c];z=selected[selected.query_cancer.eq(c)]
  hp=human[human.query_cancer.eq(c)&human.panel.eq('one_per_study_top100')][queries.columns].iloc[0].to_numpy(float)
  mouse=x[z.archs4_row.to_numpy(int)].mean(0)
  for label,v in [('Human query',q),('Human 100-study hits',hp),('Mouse 100-study hits',mouse)]:
   profile_rows.append({'query_cancer':c,'reference_panel':label,**dict(zip(queries.columns,v))})
   plot_rows.append(v);plot_labels.append(c+' '+label)
   if label!='Human query':comparisons.append({'query_cancer':c,'reference_panel':label,'pearson':float(pearsonr(q,v).statistic),'spearman':float(spearmanr(q,v).statistic),'cosine':float(q@v/(np.linalg.norm(q)*np.linalg.norm(v)))})
  retrieval_rows.append({'query_cancer':c,'reference_samples':len(db),'eligible_samples':int(eligible.sum()),'selected_samples':100,'selected_groups':100,'best_cosine':z.similarity.max(),'median_cosine':z.similarity.median(),'worst_cosine':z.similarity.min(),'deepest_unconstrained_rank':int(z.unconstrained_rank.max()),'linked_geo_records_checked':len(records)})
 pd.DataFrame(profile_rows).to_csv(O/'aggregate_hallmark_profiles.csv',index=False)
 pd.DataFrame(comparisons).to_csv(O/'profile_comparison.csv',index=False)
 pd.DataFrame(retrieval_rows).to_csv(O/'retrieval_summary.csv',index=False)
 style();columns=queries.var().sort_values(ascending=False).index
 plot=pd.DataFrame(plot_rows,index=plot_labels,columns=queries.columns)[columns];v=float(np.percentile(np.abs(plot.to_numpy()),98))
 plot.to_csv(O/'heatmap_values.csv');fig,ax=plt.subplots(figsize=(183/25.4,3.6+1.1*(len(cases)-1)));fig.subplots_adjust(left=.31,right=.89,bottom=.34 if len(cases)>1 else .52,top=.92 if len(cases)>1 else .87)
 image=ax.imshow(plot,aspect='auto',cmap='RdBu_r',vmin=-v,vmax=v,interpolation='nearest')
 ax.set_yticks(range(len(plot)),labels=plot.index);ax.set_xticks(range(50),labels=columns,rotation=90);ax.tick_params(length=0)
 for boundary in range(3,len(plot),3):ax.axhline(boundary-.5,color='black',lw=.6)
 ax.set_title('Human cancer queries and species-restricted retrievals',pad=10)
 cb=fig.colorbar(image,ax=ax,fraction=.025,pad=.02);cb.set_label('Predicted GTEx target units')
 plot_stem='human_mouse_lgg_profiles' if cases==['LGG'] else 'human_mouse_profiles'
 for ext in ['png','pdf','svg']:fig.savefig(O/f'{plot_stem}.{ext}',dpi=600)
 plt.close(fig)
 inputs=[scorepath,manifest,atlasprov,headpath,embedpath,querypath,query_manifest_path,query_score_path,helper,B/'results/study_capped_retrieval_specimen_links/aggregate_hallmark_profiles.csv']
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':{str(p):sha(p) for p in inputs},'script_sha256':sha(__file__),'mouse_h5_metadata_path':str(h5path),'ordered_mouse_metadata_sha256':digest.hexdigest(),'hallmark_order':queries.columns.tolist(),'selection_iterations':iteration,'explicit_reanalysis_links':len(links),'checkpoint_sha256':prov['checkpoint_sha256'],'preprocessing':prov['preprocessing'],'backbone_inference_rerun':False,'head_retrained':False,'head_parity_max_abs_difference':max_difference,'zero_shot_species_transfer':True,'elapsed_seconds':time.monotonic()-started}
 (O/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 (O/'qa.json').write_text(json.dumps({'status':'passed','mouse_only':True,'query_cases':cases,'unique_gsm_per_query':selected.groupby('query_cancer').gsm.nunique().to_dict(),'unique_linked_study_groups_per_query':selected.groupby('query_cancer').study_group_id.nunique().to_dict(),'recorded_reanalysis_conflicts':0,'human_reference_results_modified':False,'query_unchanged':True,'head_cache_parity_passed':True,'cache_sample_order_verified':True,'selection_stable':True},indent=2)+'\n')
 log(pd.DataFrame(comparisons).to_string(index=False));log('Mouse retrieval complete; frozen panel saved. Metadata review follows separately.')

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--cancers',nargs='+',choices=['BRCA','LUAD','HNSC','LGG'],default=['LGG'])
 parser.add_argument('--output-dir',type=Path,default=O)
 parser.add_argument('--cache-root',type=Path,default=DEFAULT_CACHE)
 parser.add_argument('--geo-cache',type=Path,default=Path('/tmp/bridge-three-cancer-geo-cache'))
 parser.add_argument('--exclude-gse',action='append',default=['GSE208349'],help='Reviewed human-origin species conflicts; excludes matching reference GSE memberships')
 args=parser.parse_args();O=args.output_dir.resolve()
 if args.cancers!=['LGG'] and O==(B/'results/mouse_lgg_verified_study_retrieval').resolve():parser.error('Use a separate --output-dir to preserve the existing LGG-only run')
 main(args)
