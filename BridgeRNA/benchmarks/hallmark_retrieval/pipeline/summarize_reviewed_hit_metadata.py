#!/usr/bin/env python3
"""Summarize source-reviewed GSM decisions for frozen study-diverse retrievals.

The reviewed CSV is a curated input, not an automated keyword classifier.
No retrieval, model inference, diagnosis refitting or source-metadata editing.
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
import hashlib,json
import numpy as np
import pandas as pd
import nbformat

B=Path(__file__).resolve().parents[1]
BASE=B/'results/study_capped_retrieval_specimen_links'
O=BASE/'metadata_review'
CASES=['BRCA','LUAD','HNSC','LGG']
STATUS=['Tumor-associated','Non-tumor','Precursor/dysplastic lesion','Unresolved/mixed']
MATERIAL=['Human tissue/primary material','Xenograft','Cell culture','Organoid/spheroid','Biological mixture','Material unresolved']

def sha(path):
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def table(frame):
 def fmt(x):return str(x).replace('|','/').replace('\n',' ')
 return '| '+' | '.join(map(fmt,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in frame.itertuples(index=False,name=None))

def main():
 O.mkdir(parents=True,exist_ok=True)
 source=BASE/'all_hits.csv';metadata=BASE/'metadata/all_hits_metadata.csv';decisions=O/'sample_annotation_decisions.csv'
 anchors=O/'query_hit_annotation_decisions.csv'
 inputs=[source,metadata,decisions,anchors,BASE/'metadata/provenance.json',BASE/'metadata/samples_all_sources.jsonl',BASE/'metadata/geo_studies_all_fields.jsonl']
 hashes={str(p.relative_to(B)):sha(p) for p in inputs}
 hits=pd.read_csv(source).fillna('');meta=pd.read_csv(metadata).fillna('');ann=pd.read_csv(decisions).fillna('');anchor=pd.read_csv(anchors).fillna('')
 assert len(hits)==400 and len(ann)==397 and ann.gsm.is_unique
 assert set(ann.gsm)==set(hits.gsm)
 assert ann.tumor_status.isin(STATUS).all() and ann.material_type.isin(MATERIAL).all()
 assert ann.decision_note.ne('').all() and ann.sample_evidence_json.ne('').all()
 actual=hits[['query_cancer','rank','gsm']].rename(columns={'query_cancer':'review_anchor_query','rank':'review_anchor_rank'})
 assert actual.merge(anchor[['review_anchor_query','review_anchor_rank','gsm']],on=['review_anchor_query','review_anchor_rank','gsm'],validate='one_to_one').shape[0]==400
 for field in ann.columns.difference(['gsm','review_anchor_query','review_anchor_rank']):
  by_gsm=anchor.merge(ann[['gsm',field]],on='gsm',validate='many_to_one',suffixes=('_anchor','_unique'))
  assert by_gsm[field+'_anchor'].eq(by_gsm[field+'_unique']).all(),f'Anchor decisions disagree with unique-GSM decisions: {field}'
 # Ensure the human/agent-reviewed evidence belongs to the actual source record.
 with (BASE/'metadata/samples_all_sources.jsonl').open() as f:records={r['gsm']:r for r in map(json.loads,f)}
 for r in ann.itertuples():
  assert r.source_geo_sha256==records[r.gsm]['geo_sample']['record_sha256'],r.gsm
  evidence=json.loads(r.sample_evidence_json)
  assert all(v==records[r.gsm]['geo_sample']['fields'].get(k,[]) for k,v in evidence.items()),r.gsm
 result=hits.merge(ann.drop(columns=['review_anchor_query','review_anchor_rank']),on='gsm',validate='many_to_one',sort=False)
 assert result[['query_cancer','rank','gsm','similarity','study_group_id']].equals(hits[['query_cancer','rank','gsm','similarity','study_group_id']])
 # Control roles and assay flags are additional source-review annotations, not
 # triggers used to determine disease or material classes.
 result['control_context']='Not established from reviewed sample metadata'
 normal=result.disease_code.isin(['NB','AB','AS','NC','NORMALBRAIN','HEALTHYBRAIN'])
 result.loc[normal,'control_context']='Non-tumor reference tissue; general donor health not established'
 result.loc[result.treatment_status.eq('Experimental control/vehicle/placebo'),'control_context']='Experimental control; does not establish a healthy donor'
 controls={('BRCA',9):'Breast-cancer comparator without diabetes; not a healthy control',('BRCA',88):'Normal-breast reference with cancer-risk context',('LUAD',22):'Adjacent-normal stomach from cancer cohort',('HNSC',48):'Genetic/control cancer-cell culture; not healthy',('HNSC',98):'Healthy volunteer; sampled wound tissue',('LGG',10):'Normal brain from tumor-context study; donor health unspecified',('LGG',23):'Cognitively healthy reference human (source-study design)',('LGG',32):'Normal brain from GBM patient/context; material uncertain',('LGG',39):'Post-mortem neurological reference/control',('LGG',42):'Normal adjacent to tumor; not independent healthy donor',('LGG',53):'Control iPSC-neuron model; not healthy patient tissue',('LGG',54):'Control organoid model',('LGG',57):'Control iPSC-neuron model',('LGG',58):'CON model comparator; donor condition not established',('LGG',73):'Control donor-derived forebrain-neuron model',('LGG',74):'Control retinal organoid',('LGG',75):'Wild-type neural model; donor health not established',('LGG',77):'SOD1 WT model; donor disease not established',('LGG',91):'Wild-type neuronal model; donor health not established'}
 for (cancer,rank),label in controls.items():result.loc[result.query_cancer.eq(cancer)&result['rank'].eq(rank),'control_context']=label
 result['assay_review_flag']='No additional assay restriction assigned by this metadata review'
 for rank,label in {50:'Ribosome-protected fragments / Ribo-seq',71:'Polysome-enriched RNA from fetal neocortex',100:'High-polysome RNA from neural culture'}.items():result.loc[result.query_cancer.eq('LGG')&result['rank'].eq(rank),'assay_review_flag']=label
 result['curation_scope']='Metadata-based source review; not pathology adjudication or biological independence validation'
 legacy_columns={c:'prior_screen_'+c for c in result.columns if c in ['metadata_group','metadata_group_rule'] or c.startswith('metadata_tag_')}
 result.rename(columns=legacy_columns).to_csv(O/'reviewed_hits.csv',index=False)
 # A compact curation table links directly to the full raw-metadata export.
 compact=result[['query_cancer','rank','gsm','series_id','study_group_id','similarity','disease_group','tumor_status','material_type','disease_evidence_scope','disease_confidence','treatment_status','control_context','reported_model_or_donor_context','assay_review_flag','decision_note']].copy()
 compact['raw_metadata_file']='../metadata/all_hits_metadata.csv'
 compact.to_csv(O/'reviewed_hit_breakdown.csv',index=False)
 for cancer,z in compact.groupby('query_cancer'):z.to_csv(O/f'{cancer}_reviewed_hits.csv',index=False)
 status=pd.crosstab(result.query_cancer,result.tumor_status).reindex(index=CASES,columns=STATUS,fill_value=0)
 assert status.sum(axis=1).eq(100).all()
 status.index.name='query_cancer';status.reset_index().to_csv(O/'disease_status_summary.csv',index=False)
 material=pd.crosstab(result.query_cancer,result.material_type).reindex(index=CASES,columns=MATERIAL,fill_value=0)
 assert material.sum(axis=1).eq(100).all()
 material.index.name='query_cancer';material.reset_index().to_csv(O/'material_summary.csv',index=False)
 detail=result.groupby(['query_cancer','disease_group','tumor_status'],sort=False).agg(hit_count=('gsm','size'),context_supported=('disease_evidence_scope',lambda x:x.eq('Sample plus supporting context').sum())).reset_index()
 detail.to_csv(O/'disease_group_summary.csv',index=False)
 result.groupby(['query_cancer','tumor_status','material_type']).size().rename('hit_count').reset_index().to_csv(O/'disease_material_counts.csv',index=False)
 result.groupby(['query_cancer','treatment_status']).size().rename('hit_count').reset_index().to_csv(O/'treatment_summary.csv',index=False)
 result.groupby(['query_cancer','tumor_status','disease_evidence_scope']).size().rename('hit_count').reset_index().to_csv(O/'evidence_scope_summary.csv',index=False)
 lg=result[result.query_cancer.eq('LGG')&result.material_type.isin(['Cell culture','Organoid/spheroid'])]
 lg[['rank','gsm','material_type','reported_model_or_donor_context','control_context','decision_note']].to_csv(O/'LGG_neural_model_contexts.csv',index=False)
 queue=result[result.tumor_status.eq('Unresolved/mixed')|result.material_type.eq('Material unresolved')|result.disease_evidence_scope.eq('Sample plus supporting context')]
 queue[compact.columns.drop('raw_metadata_file')].to_csv(O/'review_queue.csv',index=False)
 result[['query_cancer','rank','gsm','metadata_group','metadata_tag_xenograft','tumor_status','disease_group','material_type','decision_note']].rename(columns={'metadata_group':'prior_keyword_group','metadata_tag_xenograft':'prior_xenograft_keyword_flag'}).to_csv(O/'legacy_keyword_vs_review.csv',index=False)
 # Semantic regressions grounded in inspected primary records, not matching
 # assertions about how implementation functions happen to be written.
 check=result.set_index(['query_cancer','rank'])
 for rank in [67,68,85]:assert check.loc[('LGG',rank),'tumor_status']=='Non-tumor'
 assert check.loc[('LGG',29),'material_type']=='Human tissue/primary material'
 assert check.loc[('LGG',50),'material_type']=='Cell culture'
 assert check.loc[('BRCA',9),'tumor_status']=='Tumor-associated'
 assert check.loc[('BRCA',11),'material_type']=='Human tissue/primary material'
 assert check.loc[('BRCA',88),'tumor_status']=='Non-tumor'
 assert check.loc[('LUAD',26),'disease_group']=='Gallbladder cancer'
 assert check.loc[('LUAD',56),'disease_group']=='Gastric cancer'
 assert check.loc[('HNSC',62),'tumor_status']=='Non-tumor'
 assert check.loc[('HNSC',32),'material_type']=='Organoid/spheroid'
 assert result.groupby('gsm')[['tumor_status','material_type','disease_group']].nunique().le(1).all().all()
 unresolved=compact[compact.tumor_status.eq('Unresolved/mixed')|compact.material_type.eq('Material unresolved')]
 lines=['# Source-reviewed breakdown of study-diverse Hallmark hits','',
 'The frozen corrected panels contain 100 hits per query from 100 linked study groups. All 400 query-hit rows (397 unique GSMs) were reviewed against the collected sample metadata, with study descriptions and local annotations as supporting evidence. This is an agent metadata review, not clinical pathology adjudication. Retrieval ranks, scores, groups and original source records are unchanged.','',
 '## Definitions','',
 '- **Tumor-associated:** a reported neoplasm or a model derived from one. Includes in-situ and tumors whose malignant behavior is not established. Does not mean every hit is an invasive cancer, untreated patient biopsy, or pure malignant-cell population.',
 '- **Non-tumor:** source-described non-neoplastic tissue/disease/model. Does not mean a healthy donor, and does not exclude unrelated illnesses. Neural cultures can have disease-associated donor genotypes.',
 '- **Precursor/dysplastic lesion:** retained separately from invasive cancer (HSIL/CIN2; Barrett low-grade dysplasia).',
 '- **Unresolved/mixed:** insufficient or mixed evidence; no normal/cancer label is forced.',
 '- **Human tissue/primary material:** directly collected patient/donor tissue or isolated cells, including metastatic sites, autopsy and microdissected material. Primary refers to specimen preparation, not the primary tumor site. It can include pooled donor material.',
 '- **Context-supported:** study design and/or concordant source annotations resolve a broad sample label; recorded separately from explicit sample diagnoses. Source-study disease is never automatically assigned to a control.',
 '- **Treatment status:** describes recorded study timing/exposure, not lifetime clinical history. A listed regimen alone does not prove exposure before a baseline biopsy. Culture differentiation and technical processing are separate.','',
 '## Tumor versus non-tumor composition','',table(status.reset_index()),'',
 'These metadata-based counts supersede the earlier keyword screening counts. They are descriptive sample counts, not diagnostic accuracy, patient prevalence or independent biological replication.','',
 '## Material composition','',table(material.reset_index()),'',
 'Organoid/spheroid includes cortical spheroids. A study about xenografts or organoids can include direct patient tissue; only the retrieved specimen is classified. Conflicting protocol templates are retained as material unresolved.','']
 for cancer in CASES:
  frame=detail[detail.query_cancer.eq(cancer)].sort_values(['hit_count','disease_group'],ascending=[False,True]).drop(columns='query_cancer')
  lines+=['## '+cancer+' disease/context groups','',table(frame),'']
 lines+=['## LGG interpretation','',
 f"The LGG panel contains {status.loc['LGG','Tumor-associated']} tumor-associated hits, including {sum(result.query_cancer.eq('LGG') & result.disease_code.eq('GLIOMA'))} in the broad glioma family, and {status.loc['LGG','Non-tumor']} non-tumor hits; {status.loc['LGG','Unresolved/mixed']} donor condition(s) remain unresolved. Of the non-tumor hits, {sum(result.query_cancer.eq('LGG') & result.tumor_status.eq('Non-tumor') & result.material_type.eq('Cell culture'))} are cell cultures and {sum(result.query_cancer.eq('LGG') & result.tumor_status.eq('Non-tumor') & result.material_type.eq('Organoid/spheroid'))} are 3D organoid/spheroid models. The remaining {sum(result.query_cancer.eq('LGG') & result.tumor_status.eq('Non-tumor') & ~result.material_type.isin(['Cell culture','Organoid/spheroid']))} non-tumor hits are source-described brain/reference/neurological/developmental samples; their individual material qualifications are retained. Controls, disease-derived models, and healthy-donor reference material are distinguished in the per-hit annotations. These results are consistent with broad neural-context retrieval, alongside tumor matches; they do not isolate which features cause similarity.",
 '', '## Corrections to the old screen','',
 '- Astrocyte cocultures and oligodendrocyte progenitors are non-tumor models, not glioma, merely from matching astrocyt/oligodend substrings.',
 '- DP43 is primary glioma tissue in a nonxenograft-forming group, not a xenograft.',
 '- Gallbladder cancer is not bladder cancer. A gastric-adenocarcinoma sample in a misleading lung-titled study remains gastric by its sample-level diagnosis.',
 '- Primary tumor/passsage-0 or surgical tissue in a PDX/organoid study is not automatically a xenograft/organoid.',
 '- Control can describe a cancer comparator, vehicle-treated tumor model, genetically corrected neural culture or wounded tissue from a healthy volunteer. None are pooled into a healthy bucket.',
 '- Glioblastoma and medulloblastoma labels missed by the earlier keyword rules are resolved from explicit sample descriptions. Historical glioma subtype/grade/IDH labels are preserved in the source; no contemporary reclassification is imposed.',
 '', '## Remaining uncertainty','',table(unresolved[['query_cancer','rank','gsm','disease_group','material_type','decision_note']]),'',
 'All context-supported calls, in addition to unresolved disease/material records, are exported in `review_queue.csv`. Moderate-confidence calls can be revised without changing retrieval ranks. No new GEO or paper searches were performed for this review. Raw assays, clinical source records and donor identities were not independently validated. Different linked studies may still share biological material.',
 '', '## Assay comparability flags','',
 'LGG GSM2082550 is explicitly ribosome-protected fragments/Ribo-seq. GSM6602919 and GSM2667786 use polysome-enriched fractions. These flags are preserved for later eligibility/sensitivity decisions; the frozen panel is not filtered or reranked here.',
 '', '## Files and regeneration','',
 '- `sample_annotation_decisions.csv`: authoritative reviewed input, one annotation per unique GSM, including source fragments, source-record hash and qualifications.',
 '- `query_hit_annotation_decisions.csv`: review anchors covering all 400 frozen query/rank/GSM combinations.',
 '- `reviewed_hit_breakdown.csv`, cancer-specific reviewed CSVs: compact results for writing and review.',
 '- `reviewed_hits.csv`: expanded hit metadata and reviewed annotations.',
 '- `disease_status_summary.csv`, `disease_group_summary.csv`, `material_summary.csv`, `disease_material_counts.csv`, `treatment_summary.csv`, `evidence_scope_summary.csv`: reproducible descriptive counts.',
 '- `LGG_neural_model_contexts.csv`: recorded donor/model distinctions for neural cultures and organoids.',
 '- `legacy_keyword_vs_review.csv`, `review_queue.csv`, `provenance.json`, `qa.json`: audit trail and unresolved cases.',
 '', 'Run `python pipeline/summarize_reviewed_hit_metadata.py` from this benchmark directory. Edit curated decisions only against source evidence, then regenerate summaries; do not edit count tables manually.']
 (O/'METADATA_REVIEW.md').write_text('\n'.join(lines)+'\n')
 guide='''# Annotation decision guide

The curated CSV, keyed by GSM, is the input to the summary pipeline. It was
created by inspecting every selected sample's title, source, characteristics,
and relevant descriptions, with protocol and study checks for ambiguous material.
Raw evidence is preserved in `sample_evidence_json`, and the GEO-record SHA256
must match the metadata snapshot. Local canonical/GEOMeta annotations are supporting
sources, not an automatic clinical diagnosis. Source conflicts remain visible.
The full raw records remain under `../metadata/` and are never overwritten.

Broad disease groups preserve the source terminology without reclassifying
historical glioma diagnoses or decoding unexplained numeric histology codes.
Tumor-associated includes neoplasms/models and is broader than invasive cancer.
Disease, material, control context and treatment are separate axes. A culture
from a neurological-disease donor can be non-tumor yet disease-associated.
Organoid does not imply malignant or healthy. Unknown treatment is not untreated.

`Sample plus supporting context` indicates a moderate-confidence attribution
rather than an explicit sample diagnosis. `Unresolved` is used when evidence
cannot distinguish the relevant alternatives. A study label alone cannot turn
normal tissue, an unmatched tumor/normal pair, or a control model into a cancer.

Review anchors record the original query/rank/GSM. There are 397 unique GSMs
across 400 rows; shared GSMs must retain the same annotation across queries.
If amending a shared GSM, update both the unique decision and all matching
query-anchor decision rows, then run the summary pipeline and inspect its QA.
This review does not establish biological independence or perform query-identity
screening, model inference, or causal biological validation.
'''
 (O/'ANNOTATION_GUIDE.md').write_text(guide)
 assert all(sha(p)==hashes[str(p.relative_to(B))] for p in inputs)
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':hashes,'script_sha256':sha(__file__),'annotation_method':'Codex review of source sample metadata; curated decisions are explicit input, no automatic keyword disease classifier','source_priority':['Sample title/source/characteristics/description','Sample-specific protocols','Matched study design and source annotations as qualified support'],'sampling':'Frozen corrected one-per-linked-study panels, 100 each; 397 unique GSMs across 400 query-hit rows','limitations':['Metadata review, not clinical/pathology adjudication','Context-supported calls retain moderate confidence','No tissue/culture inference from external In Vitro labels alone','No new inference, retrieval, cohort selection or donor deduplication','Original assay-mix and biological-overlap limitations remain']}
 (O/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 (O/'qa.json').write_text(json.dumps({'status':'passed','hit_rows':400,'unique_gsm':397,'all_rows_have_decisions_and_source_evidence':True,'all_source_record_hashes_match':True,'summary_counts_sum_to_100_per_query':True,'shared_gsm_annotations_consistent':True,'ranks_scores_groups_unchanged':True,'raw_source_files_unchanged':True,'semantic_correction_checks_passed':True,'unknown_disease_hit_rows':int(result.tumor_status.eq('Unresolved/mixed').sum()),'unknown_material_hit_rows':int(result.material_type.eq('Material unresolved').sum())},indent=2)+'\n')
 report=BASE/'ANALYSIS_REPORT.md'
 marker='> Metadata update: '
 text=report.read_text()
 note=marker+'The keyword-screen metadata counts below are retained as historical output and contain known errors. Use [the source-reviewed breakdown](metadata_review/METADATA_REVIEW.md) and `metadata_review/reviewed_hit_breakdown.csv` for the current annotations. Retrieval scores and ranks are unchanged.\n\n'
 if marker not in text:
  heading,body=text.split('\n',1);report.write_text(heading+'\n\n'+note+body.lstrip('\n'))
 update_notebook()
 print(status.to_string());print('\n'+material.to_string());print('Metadata review summaries and source-evidence QA passed.')

def update_notebook():
 path=B/'hallmark_retrieval.ipynb';nb=nbformat.read(path,as_version=4);tag='reviewed-hit-metadata'
 nb.cells=[c for c in nb.cells if tag not in c.get('metadata',{}).get('tags',[])]
 # Suppress the known-flawed keyword-screen table in the active corrected panel.
 for c in nb.cells:
  if 'study-capped-retrieval' in c.get('metadata',{}).get('tags',[]) and c.cell_type=='code':
   c.source=c.source.replace("display(pd.read_csv(study_capped / 'metadata_category_summary.csv'))","# Reviewed sample metadata is summarized in the following section; legacy keyword counts are retained only for auditing.")
 md=nbformat.v4.new_markdown_cell('## Source-reviewed metadata of the 100-study panels\n\nEach frozen panel contains 100 samples from distinct linked study groups. Sample-level metadata is reviewed separately for disease, material and treatment/control context. **Tumor-associated** includes neoplasms and tumor-derived models, with no blanket claim of invasive malignancy. **Non-tumor** includes neurological/inflammatory disease and experimental models, not just healthy donors. Context-supported and unresolved calls remain explicit. Study disease labels do not override normal/control sample descriptions. These reviewed summaries supersede the earlier keyword screening labels.\n\nThe LGG panel contains tumor matches alongside neural cultures, organoids, reference tissue and neurological-disease tissue, supporting broad neural-context similarity without isolating its cause. Some hits use Ribo-seq or polysomal RNA and are flagged for later comparability review; the panel is preserved. Full decisions and evidence: `results/study_capped_retrieval_specimen_links/metadata_review/METADATA_REVIEW.md`.')
 md.metadata['tags']=[tag]
 code=nbformat.v4.new_code_cell("metadata_review = Path('results/study_capped_retrieval_specimen_links/metadata_review')\nassert json.loads((metadata_review / 'qa.json').read_text())['status'] == 'passed'\ndisplay(pd.read_csv(metadata_review / 'disease_status_summary.csv'))\ndisplay(pd.read_csv(metadata_review / 'material_summary.csv'))\nreviewed_hits = pd.read_csv(metadata_review / 'reviewed_hit_breakdown.csv')\nassert reviewed_hits.groupby('query_cancer').size().eq(100).all()\ndisplay(reviewed_hits.loc[reviewed_hits.tumor_status.eq('Unresolved/mixed') | reviewed_hits.material_type.eq('Material unresolved'), ['query_cancer','rank','gsm','disease_group','material_type','decision_note']])")
 code.metadata['tags']=[tag]
 position=next((i+1 for i,c in reversed(list(enumerate(nb.cells))) if 'study-capped-retrieval' in c.get('metadata',{}).get('tags',[])),len(nb.cells))
 nb.cells[position:position]=[md,code];nbformat.write(nb,path)

if __name__=='__main__':main()
