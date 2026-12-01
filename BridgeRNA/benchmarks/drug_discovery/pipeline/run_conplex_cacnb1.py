#!/usr/bin/env python3
"""Small pretrained ConPLex screen of frozen ChEMBL-linked CACNB1 candidates."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import hashlib,json,time,sqlite3,importlib.metadata,subprocess,logging
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from conplex_dti.featurizer import ProtBertFeaturizer,MorganFeaturizer
from conplex_dti.model.architectures import SimpleCoembeddingNoSigmoid
ROOT = _RELEASE_ROOT; B=ROOT/'benchmarks/drug_discovery';OUT=B/'results/conplex_cacnb1';WORK=B/'work/conplex_cacnb1'
def say(x):print(x,flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
 say('Estimate: first-run protein-model download may take several minutes; inference for 1 protein/9 compounds should take under a minute after loading.')
 torch.manual_seed(61998);np.random.seed(61998)
 edgepath=ROOT/'benchmarks/_support/deweerd_replication/results/evaluation2_expanded/chembl37_broad_drug_target_edges.csv.gz'
 edges=pd.read_csv(edgepath);edges=edges[edges.target_gene.eq('CACNB1')];assert len(edges)==9
 db=next((B/'research_archive/deweerd_replication/work/chembl37_sqlite').rglob('*.db'));c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 accessions=edges.accession.unique();assert len(accessions)==1
 seqs=c.execute('select distinct sequence from component_sequences where accession=?',(accessions[0],)).fetchall();assert len(seqs)==1;seq=seqs[0][0]
 rows=[]
 for _,r in edges.iterrows():
  smi=c.execute('select cs.canonical_smiles from compound_structures cs join molecule_dictionary md on md.molregno=cs.molregno where md.chembl_id=?',(r.drug_id,)).fetchone()[0]
  assert Chem.MolFromSmiles(smi) is not None
  rows.append(dict(gene='CACNB1',uniprot=accessions[0],protein_sequence=seq,compound=r.drug_name,chembl_id=r.drug_id,smiles=smi))
 manifest=pd.DataFrame(rows);manifest.to_csv(OUT/'candidate_manifest.csv',index=False)
 (OUT/'CACNB1.fasta').write_text('>'+accessions[0]+' CACNB1 ChEMBL37\n'+seq+'\n')
 manifest[['uniprot','chembl_id','protein_sequence','smiles']].to_csv(OUT/'prediction_inputs.tsv',sep='\t',header=False,index=False)
 assert len(seq)<=1022,'Official featurizer would truncate sequence'
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');say(f'Inputs validated: 9 candidates, {accessions[0]}, {len(seq)} residues; device={device}')
 say('heartbeat 0/9: loading ProtBert and computing one protein embedding')
 target=ProtBertFeaturizer(save_dir=WORK,per_tok=False).to(device)
 with torch.inference_mode():embedding=target._transform(seq)
 assert embedding.shape==(1024,) and torch.isfinite(embedding).all()
 np.save(WORK/'CACNB1_protbert.npy',embedding.cpu().numpy())
 drug=MorganFeaturizer(save_dir=WORK)
 fingerprints=torch.stack([drug._transform(s) for s in manifest.smiles]).to(device)
 assert fingerprints.shape==(9,2048) and (fingerprints.sum(1)>0).all()
 model=SimpleCoembeddingNoSigmoid(2048,1024,1024).to(device)
 checkpoint=WORK/'ConPLex_v1_BindingDB.pt'
 model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True));model.eval()
 say('heartbeat 0/9: inputs encoded; scoring frozen pretrained interaction model')
 with torch.inference_mode():scores=model(fingerprints,embedding.to(device).unsqueeze(0).expand(9,-1)).cpu().numpy()
 assert scores.shape==(9,) and np.isfinite(scores).all()
 result=manifest.drop(columns='protein_sequence').copy();result['conplex_score']=scores
 result=result.sort_values(['conplex_score','chembl_id'],ascending=[False,True]).reset_index(drop=True);result.insert(0,'predicted_rank',result.conplex_score.rank(method='min',ascending=False).astype(int));result.to_csv(OUT/'ranked_predictions.csv',index=False)
 limitations=['Scores are uncalibrated learned cosine similarity, not binding probabilities, affinities, or docking energies.','Candidate set comes from broad ChEMBL annotations; not all edges demonstrate direct binding to CACNB1.','No training-set overlap audit or independent validation; known interactions may have appeared during training.','No matched decoys or known direct CACNB1 positive control; this is an exploratory screen, not a performance benchmark.','No inhibition/activation, muscle specificity, therapeutic direction, or efficacy is inferred.','Single ChEMBL-mapped sequence Q02641; no isoform comparison.']
 provenance={'model':'ConPLex_v1_BindingDB','checkpoint_sha256':sha(checkpoint),'source_edges_sha256':sha(edgepath),'manifest_sha256':sha(OUT/'candidate_manifest.csv'),'protein_sequence_sha256':hashlib.sha256(seq.encode()).hexdigest(),'protein_length':len(seq),'seed':61998,'device':str(device),'proteins':1,'pairs':9,'score':'cosine similarity, higher first; tied scores share minimum rank','elapsed_seconds':time.monotonic()-start,'versions':{x:importlib.metadata.version(x) for x in ['conplex-dti','torch','transformers','rdkit','numpy']},'limitations':limitations}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 (OUT/'REPORT.md').write_text('# CACNB1 candidate screen with pretrained ConPLex\n\n'+result[['predicted_rank','compound','chembl_id','conplex_score']].to_markdown(index=False)+'\n\n## Interpretation\n\n'+'\n'.join('- '+x for x in limitations)+'\n')
 say('heartbeat 9/9: complete; elapsed='+str(round(time.monotonic()-start,1))+'s');say(result[['predicted_rank','compound','conplex_score']].to_string(index=False))
if __name__=='__main__':main()
