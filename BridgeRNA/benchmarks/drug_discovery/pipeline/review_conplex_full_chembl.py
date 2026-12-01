#!/usr/bin/env python3
"""Audit full-screen leaders against their saved assays, without new inference."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import sqlite3,json
import pandas as pd,numpy as np
B=Path(__file__).resolve().parents[1];OUT=B/'results/conplex_full_chembl';WORK=B/'work/conplex_full_chembl'
def main():
 d=pd.read_csv(OUT/'ranked_predictions.csv');m=pd.read_csv(OUT/'candidate_manifest.csv');s=pd.read_csv(OUT/'screening_summary.csv')
 # Summaries distinguish source salt/form records from scored parent compounds.
 if 'included_compounds' in s:s=s.rename(columns={'included_compounds':'included_source_records','excluded_compounds':'excluded_source_records'})
 s['parent_compounds_scored']=s.gene.map(d.groupby('gene').size());s.to_csv(OUT/'screening_summary.csv',index=False)
 db=next((B/'research_archive/deweerd_replication/work/chembl37_sqlite').rglob('*.db'));c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 top=d.groupby('gene',sort=False).head(1);evidence=[]
 for _,r in top.iterrows():
  ids=m[m.gene.eq(r.gene)&m.chembl_id.eq(r.chembl_id)].molregno
  a=pd.read_parquet(WORK/f'{r.gene}_activity_records.parquet');q=a[a.molregno.isin(ids)].copy();q.insert(0,'compound',r.compound);q.insert(0,'gene',r.gene);q.insert(0,'parent_chembl_id',r.chembl_id)
  for item in q.to_dict('records'):
   detail=c.execute('select a.description,td.pref_name,td.target_type,doc.doi,doc.pubmed_id from activities ac join assays a on a.assay_id=ac.assay_id join target_dictionary td on td.tid=a.tid left join docs doc on doc.doc_id=ac.doc_id where ac.activity_id=?',(int(item['activity_id']),)).fetchone()
   item.update(dict(zip(['assay_description','target_name','target_type','doi','pubmed_id'],detail)));evidence.append(item)
 pd.DataFrame(evidence).to_csv(OUT/'top_hit_activity_evidence.csv',index=False)
 supported=d[d.single_protein_binding_pchembl_ge5_records.gt(0)].sort_values(['gene','predicted_rank','chembl_id']);supported.to_csv(OUT/'measured_binding_subset_ranked.csv',index=False)
 leaders=supported.groupby('gene',sort=False).head(1);leaders.to_csv(OUT/'measured_binding_subset_leaders.csv',index=False)
 notes={
 'CACNB1':'Phloroglucinol remains the leader, but its source link is a channel-complex-group mechanism, not a quantitative CACNB1 binding assay.',
 'SETD7':'Sitagliptin leads the full panel; its available SETD7 row reports 6% inhibition. That is weak inhibition in that assay, not confirmation of strong binding. The model ranking does not establish activity.',
 'ATP1A2':'Redafamdastat leads but its source assay reports −2% inhibition and explicitly Not Active. Do not prioritize as an experimentally supported ATP1A2 inhibitor on this evidence.',
 'TGFB2':'Galunisertib remains the leader; the previously documented TGFBR1/ALK5 versus TGFB2 ligand mismatch remains unresolved. A positive ChEMBL row or ConPLex score does not repair target identity.',
 'CYP1B1':'CHEMBL4456278 leads; its three associated rows are stability measurements (100%), not affinity or enzyme inhibition. Do not count stability assays as binding support.',
 'MMP2':'CHEMBL328381 leads; one recorded IC50 is 2000 nM. The record is functional rather than meeting the optional strict binding-assay filter; its potency and assay context still need review.',
 'BIRC5':'Menadione leads, but the associated inhibition rows contain no numeric standard value. These records alone do not establish direct survivin binding or radiation protection.',
 'CPT1A':'CHEMBL3431614 leads with a recorded IC50 of 168.25 nM. This is an enzyme-inhibition lead to review, not evidence of a beneficial radiation intervention.',
 'DPP4':'CHEMBL3944427 leads; activity records include IC50 1.90 nM and other kinetic/affinity records. This is a supported enzyme-inhibitor connection, not proof of therapeutic relevance after radiation.'}
 report=['# Full ChEMBL37 candidate screen with pretrained ConPLex','',f'Scored **{len(d):,} parent-compound–gene pairs** from **{len(m):,} recorded associations**. Excluded {(~m.included).sum()} source records; {m.included.sum()-len(d)} included salt/form records collapsed to parents. {d.smiles.nunique():,} unique canonical SMILES. No training, no truncation.','',s.to_markdown(index=False),'','## Highest model score per gene','',top[['condition','gene','compound','chembl_id','conplex_score']].to_markdown(index=False,floatfmt='.6f'),'','## Recorded assay evidence for each leader','']
 for gene,note in notes.items():report.extend(['- **'+gene+':** '+note])
 report.extend(['','## Optional measured-binding subset','', 'This additional descriptive view retains candidates already meeting the audit criterion: exact single-protein target, binding assay type B, confidence >=9, equality relation, no validity flag, Ki/Kd/IC50 endpoint and pChEMBL>=5. It is an evidence filter applied after scoring, not an independent model validation. It can omit valid functional enzyme assays and still inherits ChEMBL target-curation errors. Full rankings are preserved unchanged.','',leaders[['gene','compound','chembl_id','conplex_score']].to_markdown(index=False,floatfmt='.6f'),'','## Interpretation and limits','', '- The raw top hit is not automatically the best experimentally active compound. Known inactive/weak-inhibition rows and stability-only associations occur among the leaders. This screen does not justify using model score alone as a compound-selection rule.', '- All recorded candidates are a heterogeneous mixture of tested positives, negatives, mechanisms, selectivity groups and stability endpoints; exact protein versus family/complex labels are retained.', '- Higher cosine similarity is not a calibrated binding probability, affinity, statistical significance, or treatment-benefit estimate. Absolute scores should not be compared across genes as target importance.', '- Training-set overlap, target-matched negative controls and independent predictive accuracy were not established. The measured-activity view may reuse the same evidence used to train the pretrained model.', '- No cell-context, intervention direction, pharmacokinetic or safety validation was performed. The primary notebook and manuscript remain unchanged.', '- Read candidate_manifest.csv for original identifiers/exclusions; ranked_predictions.csv for parent-normalized full scores; top10_exact_target_per_gene.csv for exact-protein-only top tens; top_hit_activity_evidence.csv for source assay descriptions and document identifiers.'])
 (OUT/'REPORT.md').write_text('\n'.join(report)+'\n');(OUT/'top_hit_assessment.json').write_text(json.dumps({'scope':'Local assay audit of score leaders; not systematic literature review or independent validation','notes':notes},indent=2)+'\n')
 assert len(d)==14517 and len(m)==14700 and np.isfinite(d.conplex_score).all()
 print(leaders[['gene','compound','conplex_score']].to_string(index=False));print('Source and score assertions passed.')
if __name__=='__main__':main()
