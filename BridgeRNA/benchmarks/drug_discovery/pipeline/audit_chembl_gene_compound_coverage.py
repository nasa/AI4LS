#!/usr/bin/env python3
"""Count all recorded ChEMBL37 compounds, separately from filtered clinical links."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import sqlite3,json,time,hashlib
import pandas as pd
ROOT = _RELEASE_ROOT;B=ROOT/'benchmarks/drug_discovery';OUT=B/'results/chembl_gene_compound_coverage'
GENES=['CACNB1','SETD7','ATP1A2','TGFB2','CYP1B1','MMP2','BIRC5','CPT1A','DPP4']
def main():
 start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
 db=next((B/'research_archive/deweerd_replication/work/chembl37_sqlite').rglob('*.db'));c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 edgepath=ROOT/'benchmarks/_support/deweerd_replication/results/evaluation2_expanded/chembl37_broad_drug_target_edges.csv.gz';e=pd.read_csv(edgepath)
 rows=[];targets=[]
 for i,gene in enumerate(GENES,1):
  old=e[e.target_gene.eq(gene)];accessions=old.accession.unique().tolist()
  t=pd.read_sql_query('select distinct td.tid,td.chembl_id,td.pref_name,td.target_type,td.organism from target_dictionary td join target_components tc on tc.tid=td.tid join component_sequences cs on cs.component_id=tc.component_id where cs.accession in ('+','.join('?'*len(accessions))+')',c,params=accessions)
  t=t[t.organism.eq('Homo sapiens')];t.insert(0,'gene',gene);targets.extend(t.to_dict('records'))
  sets={};quant=set();potent=set()
  for _,r in t.iterrows():
   tids=int(r.tid)
   # Each association is a distinct ChEMBL molecule ID; activity includes inactive and nonbinding assays.
   mols={x[0] for x in c.execute('select distinct ac.molregno from assays a join activities ac on ac.assay_id=a.assay_id where a.tid=?',(tids,))}
   mols|={x[0] for x in c.execute('select distinct molregno from drug_mechanism where tid=?',(tids,))}
   sets[tids]=mols
   if r.target_type=='SINGLE PROTEIN':
    quant|={x[0] for x in c.execute("select distinct ac.molregno from assays a join activities ac on ac.assay_id=a.assay_id where a.tid=? and ac.standard_value is not null and ac.standard_type in ('Ki','Kd','IC50') and ac.standard_units='nM'",(tids,))}
    potent|={x[0] for x in c.execute("select distinct ac.molregno from assays a join activities ac on ac.assay_id=a.assay_id where a.tid=? and a.assay_type='B' and a.confidence_score>=9 and ac.standard_relation='=' and ac.data_validity_comment is null and ac.pchembl_value>=5 and ac.standard_type in ('Ki','Kd','IC50')",(tids,))}
  allm=set().union(*sets.values());exact=set().union(*(sets[int(r.tid)] for _,r in t[t.target_type.eq('SINGLE PROTEIN')].iterrows()));group=set().union(*(sets[int(r.tid)] for _,r in t[~t.target_type.eq('SINGLE PROTEIN')].iterrows()))
  rows.append(dict(gene=gene,uniprot=';'.join(accessions),all_recorded_molecules=len(allm),exact_single_protein_molecules=len(exact),complex_family_or_other_group_molecules=len(group),exact_protein_quantitative_Ki_Kd_IC50_molecules=len(quant),exact_protein_binding_pchembl_ge5_molecules=len(potent),previous_filtered_compounds=len(old)))
  print(f'heartbeat {i}/9 {gene}: '+str(rows[-1]),flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'compound_counts.csv',index=False);pd.DataFrame(targets).to_csv(OUT/'target_mapping.csv',index=False)
 notes=['Counts are distinct ChEMBL molecule records, without a clinical-stage filter; salts/parents are not collapsed further.','All recorded means a molecule appears in any activity or mechanism record for a human target containing the gene-mapped UniProt component. This includes tested inactive compounds and nonbinding assays, not only positive hits.','Exact single protein uses SINGLE PROTEIN target records. Complex/family/group associations are separate and do not establish binding to the individual gene product. The two sets can overlap.','Quantitative counts require a recorded Ki/Kd/IC50 in nM, but do not apply an activity cutoff.','The optional stricter binding column requires assay type B, confidence >=9, equality relation, no validity flag, and pChEMBL>=5 (nominally <=10 micromolar); this is not a universal binding-validation rule.','CYP1B1 group coverage includes a generic cytochrome-P450 family target; its broad total must not be interpreted as CYP1B1-specific hits.','Absence of a SINGLE PROTEIN target record for CACNB1/ATP1A2 does not mean the protein has no pharmacology; complex assays are recorded separately.']
 (OUT/'REPORT.md').write_text('# ChEMBL37 gene–compound coverage\n\n'+(' | '.join(result.columns)+'\n'+' | '.join(['---']*len(result.columns))+'\n'+'\n'.join(' | '.join(map(str,row)) for row in result.itertuples(index=False,name=None)))+'\n\n'+'\n'.join('- '+n for n in notes)+'\n')
 (OUT/'provenance.json').write_text(json.dumps({'database':str(db.relative_to(ROOT)),'release':'ChEMBL37','database_bytes':db.stat().st_size,'source_edges_sha256':hashlib.sha256(edgepath.read_bytes()).hexdigest(),'counting_unit':'distinct molecule molregno / ChEMBL molecule ID','human_targets_only':True,'clinical_stage_filter':False,'elapsed_seconds':time.monotonic()-start,'limitations':notes},indent=2)+'\n')
 print(result.to_string(index=False))
if __name__=='__main__':main()
