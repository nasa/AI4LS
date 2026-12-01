#!/usr/bin/env python3
"""Screen every recorded human-target ChEMBL37 candidate for the frozen nine genes.

Read-only source SQLite; all association classes retained, explicit non-small-
molecule exclusions, exact SMILES cached once, frozen sequence embeddings reused.
"""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import argparse,hashlib,json,time,sqlite3,importlib.metadata,logging
import numpy as np
import pandas as pd
import torch
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
from conplex_dti.featurizer import MorganFeaturizer
from conplex_dti.model.architectures import SimpleCoembeddingNoSigmoid
ROOT = _RELEASE_ROOT;B=ROOT/'benchmarks/drug_discovery'
OUT=B/'results/conplex_full_chembl';WORK=B/'work/conplex_full_chembl'
PANEL=B/'results/conplex_condition_candidates/protein_manifest.csv'
TARGETS=B/'results/chembl_gene_compound_coverage/target_mapping.csv'
CHECKPOINT=B/'work/conplex_cacnb1/ConPLex_v1_BindingDB.pt'
def say(s):print(s,flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--batch-size',type=int,default=256);args=parser.parse_args()
 start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
 say('Startup estimate: 10–30 minutes including full ChEMBL extraction and QA; cached protein embeddings, no training.')
 RDLogger.DisableLog('rdApp.warning');torch.manual_seed(61998);np.random.seed(61998);torch.set_num_threads(4)
 proteins=pd.read_csv(PANEL);targets=pd.read_csv(TARGETS);assert len(proteins)==9
 db=next((B/'research_archive/deweerd_replication/work/chembl37_sqlite').rglob('*.db'));c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 c.execute('pragma temp_store=MEMORY')
 tids=targets.tid.unique().astype(int).tolist()
 # Temporary in-memory index only: no index or table is added to the source DB.
 c.execute('create temp table panel_assays as select assay_id,tid,assay_type,confidence_score from assays where tid in ('+','.join('?'*len(tids))+')',tids)
 c.execute('create index temp.panel_assays_tid on panel_assays(tid)')
 all_manifests=[];evidence=[]
 for i,p in proteins.iterrows():
  gene=p.gene;gt=targets[targets.gene.eq(gene)];gids=gt.tid.astype(int).tolist()
  records=pd.read_sql_query('''select ac.activity_id,ac.molregno,pa.tid,pa.assay_type,pa.confidence_score,ac.standard_type,ac.standard_relation,ac.standard_value,ac.standard_units,ac.pchembl_value,ac.data_validity_comment,ac.activity_comment from panel_assays pa join activities ac on ac.assay_id=pa.assay_id where pa.tid in ('''+','.join('?'*len(gids))+')',c,params=gids)
  mechanisms=pd.read_sql_query('select molregno,tid from drug_mechanism where tid in ('+','.join('?'*len(gids))+')',c,params=gids)
  links=pd.concat([records[['molregno','tid']],mechanisms[['molregno','tid']]]).drop_duplicates()
  ids=sorted(links.molregno.unique().astype(int).tolist())
  # SQLite parameters are chunked to remain portable across variable-number limits.
  molecules=[]
  for offset in range(0,len(ids),500):
   chunk=ids[offset:offset+500]
   molecules.extend(pd.read_sql_query('select md.molregno,md.chembl_id as source_chembl_id,pmd.chembl_id,pmd.pref_name,pmd.molecule_type,pmd.max_phase,cs.canonical_smiles from molecule_dictionary md left join molecule_hierarchy mh on mh.molregno=md.molregno join molecule_dictionary pmd on pmd.molregno=coalesce(mh.parent_molregno,md.molregno) left join compound_structures cs on cs.molregno=pmd.molregno where md.molregno in ('+','.join('?'*len(chunk))+')',c,params=chunk).to_dict('records'))
  mol=pd.DataFrame(molecules);assert len(mol)==len(ids)
  target_types=gt.set_index('tid').target_type.to_dict()
  for r in mol.to_dict('records'):
   mid=int(r['molregno']);pair_targets=links[links.molregno.eq(mid)].tid.astype(int).tolist();types=sorted(set(target_types[x] for x in pair_targets));assoc=records[records.molregno.eq(mid)];specific=assoc[assoc.tid.isin(gt[gt.target_type.eq('SINGLE PROTEIN')].tid)]
   strict=specific[specific.assay_type.eq('B')&specific.confidence_score.ge(9)&specific.standard_relation.eq('=')&specific.data_validity_comment.isna()&specific.pchembl_value.ge(5)&specific.standard_type.isin(['Ki','Kd','IC50'])]
   reason='';canonical=''
   if r['molecule_type'] not in ['Small molecule','Unknown',None]:reason='Not a small molecule: '+str(r['molecule_type'])
   elif not isinstance(r['canonical_smiles'],str) or not r['canonical_smiles']:reason='No canonical SMILES'
   else:
    structure=Chem.MolFromSmiles(r['canonical_smiles'])
    if structure is None:reason='Invalid SMILES'
    else:
     canonical=Chem.MolToSmiles(structure,isomericSmiles=True)
     if r['molecule_type'] in ['Unknown',None] and (Descriptors.MolWt(structure)>1500 or structure.GetNumHeavyAtoms()>100):reason='Unknown type with large structure (>1500 Da or >100 heavy atoms)'
   all_manifests.append(dict(condition=p.condition,gene=gene,uniprot=p.uniprot,source_chembl_id=r['source_chembl_id'],chembl_id=r['chembl_id'],compound=r['pref_name'] if isinstance(r['pref_name'],str) else r['chembl_id'],molregno=mid,molecule_type=r['molecule_type'],max_phase=r['max_phase'],smiles=canonical,source_smiles=r['canonical_smiles'],included=not bool(reason),exclusion_reason=reason,has_single_protein_association='SINGLE PROTEIN' in types,has_group_or_complex_association=any(x!='SINGLE PROTEIN' for x in types),target_types=';'.join(types),target_ids=';'.join(gt[gt.tid.isin(pair_targets)].chembl_id.tolist()),activity_records=len(assoc),single_protein_activity_records=len(specific),single_protein_binding_pchembl_ge5_records=len(strict)))
  # Full compact assay data go to ignored work; source target mapping remains explicit.
  records.to_parquet(WORK/f'{gene}_activity_records.parquet',index=False)
  evidence.append(dict(gene=gene,all_recorded_compounds=len(ids),activity_records=len(records)))
  say(f'preparation heartbeat {i+1}/9 genes; {gene}: {len(ids)} candidate records, {len(records)} assays; elapsed={time.monotonic()-start:.1f}s')
 manifest=pd.DataFrame(all_manifests);assert len(manifest)==14700
 assert not manifest.duplicated(['gene','source_chembl_id']).any()
 # Freeze all candidate and protein metadata before scoring, including exclusions.
 manifest.to_csv(OUT/'candidate_manifest.csv',index=False);proteins.to_csv(OUT/'protein_manifest.csv',index=False);targets.to_csv(OUT/'target_mapping.csv',index=False)
 selected_raw=manifest[manifest.included].copy()
 selected_rows=[]
 for (gene,parent),q in selected_raw.groupby(['gene','chembl_id'],sort=False):
  r=q.iloc[0].to_dict();assert q.smiles.nunique()==1
  r['source_chembl_ids']=';'.join(sorted(q.source_chembl_id.unique()))
  for key in ['has_single_protein_association','has_group_or_complex_association']:r[key]=bool(q[key].any())
  for key in ['activity_records','single_protein_activity_records','single_protein_binding_pchembl_ge5_records']:r[key]=int(q[key].sum())
  for key in ['target_types','target_ids']:r[key]=';'.join(sorted(set(';'.join(q[key]).split(';'))))
  selected_rows.append(r)
 selected=pd.DataFrame(selected_rows)
 selected[selected.has_single_protein_association].to_csv(OUT/'exact_target_scoring_panel.csv',index=False)
 manifest[~manifest.included].to_csv(OUT/'exclusions.csv',index=False)
 say(f'Frozen before inference: {len(manifest)} total links; {len(selected)} scoreable; {(~manifest.included).sum()} excluded source records; parent normalization collapses {len(selected_raw)-len(selected)} included source records.')
 pd.DataFrame(evidence).to_csv(OUT/'source_coverage.csv',index=False)
 # Exact canonical SMILES duplicates share features and scores, with IDs retained in outputs.
 unique_smiles=selected.smiles.drop_duplicates().tolist();fp_path=WORK/'morgan_fingerprints.npy';drug=MorganFeaturizer(save_dir=WORK)
 fingerprint=[];fp_start=time.monotonic()
 for i,smi in enumerate(unique_smiles):
  f=drug._transform(smi).numpy();assert f.shape==(2048,) and np.isfinite(f).all() and f.sum()>0;fingerprint.append(f)
  if (i+1)%1000==0 or i+1==len(unique_smiles):
   elapsed=time.monotonic()-fp_start;say(f'fingerprint heartbeat {i+1}/{len(unique_smiles)}; elapsed={elapsed:.1f}s; ETA={elapsed/(i+1)*(len(unique_smiles)-i-1):.1f}s')
 fps=np.stack(fingerprint).astype(np.float32);np.save(fp_path,fps);pd.DataFrame({'smiles':unique_smiles}).to_csv(WORK/'fingerprint_order.csv',index=False);lookup={s:i for i,s in enumerate(unique_smiles)}
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');model=SimpleCoembeddingNoSigmoid(2048,1024,1024).to(device);model.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True));model.eval()
 done=0;score_start=time.monotonic();results=[];embedding_hashes={}
 for _,p in proteins.iterrows():
  prior=_load_benchmark_json(B/'results/conplex_cacnb1/provenance.json') if p.gene=='CACNB1' else None
  assert hashlib.sha256(p.sequence.encode()).hexdigest()==p.sha256
  if prior:assert prior['protein_sequence_sha256']==p.sha256
  cache=B/'work/conplex_cacnb1/CACNB1_protbert.npy' if p.gene=='CACNB1' else B/f'work/conplex_condition_candidates/{p.gene}_protbert.npy'
  emb=torch.tensor(np.load(cache),device=device);assert emb.shape==(1024,) and torch.isfinite(emb).all();embedding_hashes[p.gene]=sha(cache)
  q=selected[selected.gene.eq(p.gene)].copy();unique=q.smiles.drop_duplicates().tolist();scored={}
  for off in range(0,len(unique),args.batch_size):
   smiles=unique[off:off+args.batch_size];f=torch.tensor(fps[[lookup[x] for x in smiles]],device=device)
   with torch.inference_mode():values=model(f,emb.unsqueeze(0).expand(len(smiles),-1)).detach().cpu().numpy().reshape(-1)
   assert len(values)==len(smiles) and np.isfinite(values).all();scored.update(zip(smiles,values))
  q['conplex_score']=q.smiles.map(scored);q['predicted_rank']=q.conplex_score.rank(method='min',ascending=False).astype(int)
  q['exact_target_rank']=pd.Series(pd.NA,index=q.index,dtype='Int64');mask=q.has_single_protein_association;q.loc[mask,'exact_target_rank']=q.loc[mask,'conplex_score'].rank(method='min',ascending=False).astype('Int64')
  results.append(q);q.sort_values(['predicted_rank','chembl_id']).to_csv(OUT/f'{p.gene}_ranked_predictions.csv',index=False)
  done+=len(q);elapsed=time.monotonic()-score_start;say(f'scoring heartbeat {done}/{len(selected)}; {p.gene}; elapsed={elapsed:.1f}s; ETA={elapsed/max(done,1)*(len(selected)-done):.1f}s')
 result=pd.concat(results).sort_values(['condition','gene','predicted_rank','chembl_id']);result.to_csv(OUT/'ranked_predictions.csv',index=False)
 top=result.groupby('gene',sort=False).head(10);top.to_csv(OUT/'top10_per_gene.csv',index=False)
 exact=result[result.has_single_protein_association].sort_values(['gene','exact_target_rank','chembl_id']).groupby('gene',sort=False).head(10);exact.to_csv(OUT/'top10_exact_target_per_gene.csv',index=False)
 summary=manifest.groupby(['condition','gene'],sort=False).agg(all_recorded_compounds=('chembl_id','size'),included_compounds=('included','sum'),exact_protein_compounds=('has_single_protein_association','sum')).reset_index();summary=summary.rename(columns={'included_compounds':'included_source_records'});summary['excluded_source_records']=summary.all_recorded_compounds-summary.included_source_records;summary['parent_compounds_scored']=summary.gene.map(result.groupby('gene').size());summary.to_csv(OUT/'screening_summary.csv',index=False)
 # Check the previously scored panel without redefining its chemistry or ranking.
 old=pd.read_csv(B/'results/conplex_condition_candidates/ranked_predictions.csv');check=result.merge(old[['gene','chembl_id','conplex_score']],on=['gene','chembl_id'],suffixes=('','_previous'));assert len(check)==len(old), str(old.merge(result[['gene','chembl_id']],on=['gene','chembl_id'],how='left',indicator=True).query("_merge == 'left_only'")[["gene","chembl_id"]])
 delta=float(abs(check.conplex_score-check.conplex_score_previous).max());assert delta<2e-6
 provenance={'model':'ConPLex_v1_BindingDB','checkpoint_sha256':sha(CHECKPOINT),'inputs':{str(p.relative_to(ROOT)):sha(p) for p in [PANEL,TARGETS,OUT/'candidate_manifest.csv',OUT/'protein_manifest.csv']},'database':str(db.relative_to(ROOT)),'database_release':'ChEMBL37','seed':61998,'device':str(device),'batch_size':args.batch_size,'proteins':9,'recorded_pairs':len(manifest),'scored_pairs':len(result),'unique_smiles':len(unique_smiles),'excluded_source_records':int((~manifest.included).sum()),'included_source_records':len(selected_raw),'parent_compound_normalization':True,'collapsed_salt_form_records':len(selected_raw)-len(selected),'unknown_type_structure_rule':'Retain valid SMILES with <=1500 Da and <=100 heavy atoms; known biologics excluded','protein_embedding_hashes':embedding_hashes,'all_proteins_untruncated':True,'elapsed_seconds':time.monotonic()-start,'previous_panel_max_absolute_difference':delta,'score_definition':'Learned cosine similarity, descending within gene; tied values share minimum rank. Not calibrated affinity or probability.','versions':{x:importlib.metadata.version(x) for x in ['conplex-dti','torch','transformers','rdkit','numpy','pandas']},'limitations':['All assay-associated candidates include inactive tested compounds; association does not equal validated binding.','Complex/family associations do not establish interaction with this individual gene product.','Exact-protein labels reflect ChEMBL target curation and may still require mechanism review (e.g. TGFB2/galunisertib).','No assessment of training-set overlap, independent predictive accuracy, inhibition direction or therapeutic benefit.','Only known ChEMBL-associated compounds per gene are screened, not the full chemical universe.','Single mapped full-length precursor/isoform sequence per gene; complexes and processing are not modeled.']}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');(OUT/'validation.json').write_text(json.dumps({'frozen_manifest_pairs':len(manifest),'scored_pairs':len(result),'unique_gene_compound_ids':not result.duplicated(['gene','chembl_id']).any(),'all_scores_finite':bool(np.isfinite(result.conplex_score).all()),'all_nine_genes_scored':result.gene.nunique()==9,'manifest_saved_before_scoring':True,'previous_panel_pairs_reproduced':len(check),'previous_panel_max_absolute_difference':delta,'no_training':True},indent=2)+'\n')
 lines=['# Full ChEMBL37 candidate screen with pretrained ConPLex','',f'Scored {len(result):,} gene–compound pairs ({len(unique_smiles):,} unique canonical SMILES) from {len(manifest):,} recorded associations; excluded {(~manifest.included).sum()} source records and collapsed {len(selected_raw)-len(selected)} included salt/form records to parent compounds. Cached inference; no training.','',summary.to_markdown(index=False),'','## Highest-scoring recorded candidates','',result.groupby('gene',sort=False).head(1)[['condition','gene','compound','chembl_id','conplex_score','has_single_protein_association','single_protein_binding_pchembl_ge5_records']].to_markdown(index=False),'','## Interpretation','']+['- '+x for x in provenance['limitations']]+['','Full ranks, exact-target-only top tens, exclusions, target mapping and provenance are alongside. Scores do not establish treatment benefit; a top-ranked tested inactive compound remains a prediction requiring review.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');say('COMPLETE: elapsed='+str(round(time.monotonic()-start,1))+'s');say(result.groupby('gene',sort=False).head(1)[['gene','compound','chembl_id','conplex_score']].to_string(index=False))
if __name__=='__main__':main()
