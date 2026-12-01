#!/usr/bin/env python3
"""Frozen ConPLex ranking of saved compound annotations for nine shared genes."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import hashlib,json,time,sqlite3,importlib.metadata
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from conplex_dti.featurizer import ProtBertFeaturizer,MorganFeaturizer
from conplex_dti.model.architectures import SimpleCoembeddingNoSigmoid
ROOT = _RELEASE_ROOT;B=ROOT/'benchmarks/drug_discovery';OUT=B/'results/conplex_condition_candidates';WORK=B/'work/conplex_condition_candidates';SHARED=B/'work/conplex_cacnb1'
GENES={'Muscle atrophy':['CACNB1','SETD7','ATP1A2'],'Bone loss':['TGFB2','CYP1B1','MMP2'],'Radiation':['BIRC5','CPT1A','DPP4']}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def say(x):print(x,flush=True)
def main():
 start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
 say('Estimate: 1–5 minutes with cached ProtBert; nine proteins and fewer than 100 linked compounds, no training.')
 torch.manual_seed(61998);np.random.seed(61998)
 edgepath=ROOT/'benchmarks/_support/deweerd_replication/results/evaluation2_expanded/chembl37_broad_drug_target_edges.csv.gz';edges=pd.read_csv(edgepath)
 db=next((B/'research_archive/deweerd_replication/work/chembl37_sqlite').rglob('*.db'));c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 manifests=[];proteins=[];seq_by_gene={}
 for condition,genes in GENES.items():
  for gene in genes:
   subset=edges[edges.target_gene.eq(gene)];accessions=subset.accession.unique();assert len(accessions)==1
   seqs=c.execute('select distinct sequence from component_sequences where accession=?',(accessions[0],)).fetchall();assert len(seqs)==1;seq=seqs[0][0];assert len(seq)<=1022
   seq_by_gene[gene]=seq
   proteins.append(dict(condition=condition,gene=gene,uniprot=accessions[0],sequence=seq,length=len(seq),sha256=hashlib.sha256(seq.encode()).hexdigest(),truncated=False))
   for _,edge in subset.iterrows():
    mol=c.execute('select md.molregno,cs.canonical_smiles from molecule_dictionary md left join compound_structures cs on cs.molregno=md.molregno where md.chembl_id=?',(edge.drug_id,)).fetchone();assert mol
    smi=mol[1];reason=''
    if edge.molecule_type!='Small molecule':reason='Not a small molecule: '+str(edge.molecule_type)
    elif not smi:reason='No canonical SMILES'
    elif Chem.MolFromSmiles(smi) is None:reason='Invalid SMILES'
    manifests.append(dict(condition=condition,gene=gene,uniprot=accessions[0],compound=edge.drug_name,chembl_id=edge.drug_id,molregno=mol[0],molecule_type=edge.molecule_type,smiles=smi,included=not bool(reason),exclusion_reason=reason))
 manifest=pd.DataFrame(manifests);manifest.to_csv(OUT/'candidate_manifest.csv',index=False);pd.DataFrame(proteins).to_csv(OUT/'protein_manifest.csv',index=False)
 selected=manifest[manifest.included].copy();assert not selected.duplicated(['gene','chembl_id']).any()
 say(f'Frozen panel: {len(manifest)} gene–compound links; {len(selected)} included; {len(manifest)-len(selected)} excluded. All nine sequences fit without truncation.')
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');target=ProtBertFeaturizer(save_dir=WORK,per_tok=False).to(device);drug=MorganFeaturizer(save_dir=WORK)
 checkpoint=SHARED/'ConPLex_v1_BindingDB.pt';model=SimpleCoembeddingNoSigmoid(2048,1024,1024).to(device);model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));model.eval()
 results=[];done=0
 for gene,seq in seq_by_gene.items():
  part=selected[selected.gene.eq(gene)].copy();cache=WORK/f'{gene}_protbert.npy'
  if gene=='CACNB1':
   prior=_load_benchmark_json(B/'results/conplex_cacnb1/provenance.json');assert prior['protein_sequence_sha256']==hashlib.sha256(seq.encode()).hexdigest()
   emb=torch.tensor(np.load(SHARED/'CACNB1_protbert.npy'))
  elif cache.exists():emb=torch.tensor(np.load(cache))
  else:
   with torch.inference_mode():emb=target._transform(seq).cpu()
   np.save(cache,emb.numpy())
  assert emb.shape==(1024,) and torch.isfinite(emb).all()
  fps=torch.stack([drug._transform(s) for s in part.smiles]).to(device);assert (fps.sum(1)>0).all()
  with torch.inference_mode():scores=model(fps,emb.to(device).unsqueeze(0).expand(len(part),-1)).cpu().numpy().reshape(-1)
  assert np.isfinite(scores).all();part['conplex_score']=scores;part['predicted_rank']=part.conplex_score.rank(method='min',ascending=False).astype(int);results.append(part)
  done+=len(part);elapsed=time.monotonic()-start
  say(f'heartbeat {done}/{len(selected)} pairs, {gene}: {len(part)} compounds; elapsed={elapsed:.1f}s, estimated remaining={elapsed/done*(len(selected)-done):.1f}s')
 result=pd.concat(results).sort_values(['condition','gene','predicted_rank','chembl_id']);result.to_csv(OUT/'ranked_predictions.csv',index=False)
 tops=result[result.predicted_rank.eq(1)].copy();tops.to_csv(OUT/'top_hits.csv',index=False)
 # Retain quantitative activity and mechanism evidence for each winning gene-compound pair.
 acts=[];mechanisms=[]
 for _,r in tops.iterrows():
  tids=[x[0] for x in c.execute('select distinct tc.tid from target_components tc join component_sequences cs on cs.component_id=tc.component_id where cs.accession=?',(r.uniprot,))]
  query='''select ac.activity_id,ac.standard_type,ac.standard_relation,ac.standard_value,ac.standard_units,ac.pchembl_value,ac.data_validity_comment,a.assay_type,a.confidence_score,a.description,td.target_type,td.pref_name as target_name,td.chembl_id as target_id,td.organism,doc.doi,doc.pubmed_id from activities ac join assays a on a.assay_id=ac.assay_id join target_dictionary td on td.tid=a.tid left join docs doc on doc.doc_id=ac.doc_id where ac.molregno=? and a.tid in ('''+','.join('?'*len(tids))+') and ac.standard_value is not null'
  vals=pd.read_sql_query(query,c,params=[int(r.molregno),*tids]);vals.insert(0,'compound',r.compound);vals.insert(0,'gene',r.gene);acts.extend(vals.to_dict('records'))
  ms=pd.read_sql_query('select dm.mechanism_of_action,dm.action_type,dm.direct_interaction,td.target_type,td.pref_name as target_name,td.chembl_id as target_id from drug_mechanism dm left join target_dictionary td on td.tid=dm.tid where dm.molregno=?',c,params=[int(r.molregno)]);ms.insert(0,'compound',r.compound);ms.insert(0,'gene',r.gene);mechanisms.extend(ms.to_dict('records'))
 pd.DataFrame(acts).to_csv(OUT/'top_hit_activity_evidence.csv',index=False);pd.DataFrame(mechanisms).to_csv(OUT/'top_hit_mechanisms.csv',index=False)
 old=pd.read_csv(B/'results/conplex_cacnb1/ranked_predictions.csv');check=result[result.gene.eq('CACNB1')].merge(old,on='chembl_id',suffixes=('','_previous'));delta=float(abs(check.conplex_score-check.conplex_score_previous).max());assert delta<1e-6
 provenance={'model':'ConPLex_v1_BindingDB','checkpoint_sha256':sha(checkpoint),'inputs':{str(p.relative_to(ROOT)):sha(p) for p in [edgepath,OUT/'candidate_manifest.csv',OUT/'protein_manifest.csv']},'seed':61998,'device':str(device),'source_links':len(manifest),'scored_pairs':len(selected),'unique_small_molecules':selected.chembl_id.nunique(),'proteins':len(proteins),'truncation':False,'elapsed_seconds':time.monotonic()-start,'score_definition':'Uncalibrated learned cosine similarity; descending within each gene; ties share rank','versions':{x:importlib.metadata.version(x) for x in ['conplex-dti','torch','transformers','rdkit','numpy']},'limitations':['Not a performance benchmark; no negative controls or independent binding validation.','Candidate lists are unequal and preselected from ChEMBL; no global compound search.','Scores are not calibrated binding probabilities or measured affinities; do not compare scores across genes as target importance.','Broad annotations can represent complexes or indirect relationships; exact mechanisms require review.','Pretraining overlap not resolved; predictions are not independent corroboration of known ChEMBL links.','No evidence of intervention direction, tissue exposure, safety, or therapeutic benefit.','Protein/antibody candidates excluded; a top score for a single-candidate gene provides no selection among alternatives.'],'cacnb1_prior_max_score_difference':delta}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');(OUT/'validation.json').write_text(json.dumps({'all_finite':True,'all_inputs_valid_smiles':True,'no_duplicate_gene_compound_pairs':True,'all_nine_genes_scored':result.gene.nunique()==9,'no_truncation':True,'cacnb1_reproduced':delta<1e-6},indent=2)+'\n')
 say(tops[['condition','gene','compound','conplex_score']].to_string(index=False));say('COMPLETE')
if __name__=='__main__':main()
