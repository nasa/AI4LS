#!/usr/bin/env python3
"""Summarize reviewed mouse LGG hits and exact cosine contributions from caches."""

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
import numpy as np,pandas as pd,nbformat
from summarize_reviewed_hit_metadata import table

B=Path(__file__).resolve().parents[1];BASE=B/'results/mouse_lgg_verified_study_retrieval';O=BASE/'metadata_review'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 inputs=[BASE/'all_hits.csv',BASE/'metadata/samples_all_sources.jsonl',BASE/'metadata/geo_studies_all_fields.jsonl',BASE/'frozen_query_profile.csv',BASE/'retrieved_hallmark_scores.csv',O/'sample_annotation_decisions.csv',BASE/'species_exclusion_evidence.json',BASE/'profile_comparison.csv']
 hashes={str(p.relative_to(B)):sha(p) for p in inputs}
 hits=pd.read_csv(BASE/'all_hits.csv').fillna('');ann=pd.read_csv(O/'sample_annotation_decisions.csv').fillna('')
 assert len(hits)==hits.gsm.nunique()==hits.study_group_id.nunique()==100
 assert ann.gsm.is_unique and set(ann.gsm)==set(hits.gsm)
 assert hits.species.eq('mouse').all() and hits.organism_ch1.eq('Mus musculus').all()
 with (BASE/'metadata/samples_all_sources.jsonl').open() as f:records={r['gsm']:r for r in map(json.loads,f)}
 for r in ann.itertuples():
  record=records[r.gsm];assert record['geo_sample']['fields']['organism_ch1']==['Mus musculus']
  assert r.source_geo_sha256==record['geo_sample']['record_sha256']
  assert hits.set_index('gsm').loc[r.gsm,'rank']==r.review_anchor_rank
  assert all(v==record['geo_sample']['fields'].get(k,[]) for k,v in json.loads(r.sample_evidence_json).items())
 result=hits.merge(ann.drop(columns='review_anchor_rank'),on='gsm',validate='one_to_one',sort=False)
 assert result[['query_cancer','rank','gsm','study_group_id','similarity']].equals(hits[['query_cancer','rank','gsm','study_group_id','similarity']])
 result.to_csv(O/'reviewed_hits.csv',index=False)
 columns=['rank','gsm','series_id','study_group_id','similarity','tissue_context','tumor_status','explicit_glioma_description','material_type','treatment_status','control_context','reported_strain','reported_genotype','reported_age_stage','reported_sex','assay_review_flag','species_review_flag','evidence_scope','decision_note']
 result[columns].to_csv(O/'reviewed_hit_breakdown.csv',index=False)
 tissue=result.tissue_context.value_counts().rename_axis('tissue_context').reset_index(name='hit_count');tissue['percent']=tissue.hit_count # 100 fixed query-hit records
 disease=result.tumor_status.value_counts().rename_axis('tumor_status').reset_index(name='hit_count')
 material=result.material_type.value_counts().rename_axis('material_type').reset_index(name='hit_count')
 tissue.to_csv(O/'tissue_summary.csv',index=False);disease.to_csv(O/'disease_summary.csv',index=False);material.to_csv(O/'material_summary.csv',index=False)
 result.groupby('treatment_status').size().rename('hit_count').reset_index().to_csv(O/'treatment_summary.csv',index=False)
 result.groupby(['split','study_exposure']).size().rename('hit_count').reset_index().to_csv(O/'reference_exposure_summary.csv',index=False)
 result[result.assay_review_flag.ne('No additional assay restriction assigned; bulk identity not independently validated')|result.species_review_flag.str.contains('conflicting')][columns].to_csv(O/'assay_species_review_queue.csv',index=False)
 # Numerical decomposition is exact in the already-frozen 50-score space.
 query=pd.read_csv(BASE/'frozen_query_profile.csv').drop(columns='query_cancer').iloc[0]
 v=pd.read_csv(BASE/'retrieved_hallmark_scores.csv')
 assert v.gsm.tolist()==hits.gsm.tolist()
 q=query.to_numpy(float);x=v[query.index].to_numpy(float)
 u=q/np.linalg.norm(q);w=x/np.linalg.norm(x,axis=1,keepdims=True);contrib=w*u
 assert np.allclose(contrib.sum(1),hits.similarity,atol=1e-12,rtol=0)
 rows=[]
 for i,r in enumerate(result.itertuples()):
  for j,name in enumerate(query.index):
   rows.append({'rank':r.rank,'gsm':r.gsm,'tissue_context':r.tissue_context,'hallmark':name,'human_query_score':q[j],'mouse_predicted_score':x[i,j],'signed_cosine_contribution':contrib[i,j],'score_sign_relation':'shared lower predicted scores' if q[j]<0 and x[i,j]<0 else 'shared higher predicted scores' if q[j]>0 and x[i,j]>0 else 'opposite sign/zero'})
 contributions=pd.DataFrame(rows);contributions.to_csv(BASE/'per_hit_hallmark_contributions.csv',index=False)
 means=contributions.groupby('hallmark',sort=False).agg(mean_signed_cosine_contribution=('signed_cosine_contribution','mean'),shared_lower_rows=('score_sign_relation',lambda s:s.eq('shared lower predicted scores').sum()),shared_higher_rows=('score_sign_relation',lambda s:s.eq('shared higher predicted scores').sum())).reset_index().sort_values('mean_signed_cosine_contribution',ascending=False)
 means.to_csv(BASE/'mean_hallmark_contributions.csv',index=False)
 means.to_csv(O/'mean_hallmark_contributions.csv',index=False)
 assert np.isclose(means.mean_signed_cosine_contribution.sum(),hits.similarity.mean(),atol=1e-12)
 # Fixed representative ranks illustrate high-ranked contexts without choosing
 # cases on favorable biology. Full per-hit annotations are always retained.
 examples=result[result['rank'].isin([1,3,4,8,12,15,17,40,63,86,100])][columns]
 examples.to_csv(O/'selected_examples.csv',index=False)
 profile=pd.read_csv(BASE/'profile_comparison.csv');retrieval=pd.read_csv(BASE/'retrieval_summary.csv')
 n_glioma=int(result.explicit_glioma_description.astype(bool).sum())
 lines=['# Mouse-only retrieval for the human LGG query','',
 '## Question and frozen protocol','',
 'Can the unchanged human TCGA LGG centroid retrieve relevant mouse transcriptomic contexts using the frozen GTEx-trained Hallmark head? This run searches all 429,746 cached mouse reference profiles, retaining one highest-ranked sample per linked study group until 100 groups are represented. No diagnosis, tissue, genotype or assay outcome was used to favor matches. A separately documented human-origin species conflict was excluded before the final selection.',
 '', 'The query is the original 514-patient TCGA LGG mean, reproduced from saved scores and accompanied by its exact manifest. Head identity, Hallmark order, embedding/sample order and predictions on 128 reference rows were checked against the frozen cache. The backbone was not rerun and the head was not retrained.',
 '', '## Retrieval and profile agreement','',table(retrieval),'',table(profile.round(6)),'',
 'Correlations compare aggregate vectors across the same 50 coordinates; they are not classification accuracy, independent validation, or confidence intervals. Mouse scores are zero-shot predictions of human GTEx-standardized targets, not validated mouse pathway activation or direct gene-set enrichment.',
 '', '## Reviewed sample contexts','',table(tissue),'',table(disease),'',table(material),'',
 f'Explicitly labelled mouse glioma specimens among these 100 hits: **{n_glioma}**. The tumor-associated hit is a CD8 T-lymphocyte preparation from CT26.WT tumors after anti-PD-1 therapy (GSM6888296/GSE221590). It is tumor-microenvironment material, not malignant glioma cells. No-tumor-described does not establish a healthy animal: many records contain developmental stages, genetic knockouts, reporters or experimental exposures.',
 '', '## Representative source-reviewed hits','',table(examples[['rank','gsm','tissue_context','tumor_status','material_type','decision_note']]),'',
 '## What drives the numerical similarity','',table(means.head(8).round(6)),'',
 'Each contribution is unit(query)[j] × unit(mouse hit)[j]; summing all 50 exactly reproduces that hit\'s cosine. Shared low predicted scores contribute positively. These coordinates explain the ranking mathematically, without proving pathway activity, conserved mechanisms, or that a pathway causes the retrieved tissue identity.',
 '', '## Species and assay quality checks','',
 '- All final records are mouse species_id=1 and Mus musculus in the frozen reference, original H5, and fetched GEO sample tags. This is metadata screening, not a raw-sequence species audit.',
 '- GSE208349 was excluded despite its Mus musculus tag: selected GSM6341683 describes donor PBMCs and an hg38 matrix, and the study describes donor T cells. The raw species-tag-only panel is preserved under `results/mouse_lgg_study_retrieval/`. Exclusion evidence and source hashes are saved separately.',
 '- GSM6421714 has explicit mouse spleen/design/Gencode vM27 evidence but contradictory Human genome build38 processing text. It is retained as a qualified mouse sample with the processing conflict in the review queue; the template is not silently corrected.',
 '- Mixed human/mouse studies are handled at sample level: mouse embryonic face, mouse fetal germ cells and a Taf7l knock-in mouse are not excluded solely because the study title mentions human development or a human mutation.',
 '- The panel includes single-cell/low-input preparations, oxidized small RNA, CBP80 RNA immunoprecipitation, chromatoid-body fractions and targeted Tcra RACE. These are not all ordinary bulk whole-transcriptome assays. Flags are saved; no post-hoc assay-filtered retrieval was substituted.',
 '', '## Interpretation','',
 'This run does **not support a glioma-specific cross-species retrieval claim** for the current pooled query/head/reference setup. Mouse aggregate-profile agreement is weaker than the matched human search, and the retrieved contexts are primarily reproductive, olfactory/nasal and immune, with some CNS neuronal material. This is a descriptive limitation of this frozen setup, not proof that BRIDGE representations cannot transfer across species. The human-trained score head, cross-species calibration, mixed assay preparations and query specificity are not separated by this analysis.',
 '', '## Exposure and remaining limits','',table(pd.read_csv(O/'reference_exposure_summary.csv')),'',
 '- Zero-shot refers to applying the human-trained Hallmark head to mouse. The backbone already used mouse pretraining samples; this is not an unseen-mouse or unseen-study-only test.',
 '- One record per linked study group does not guarantee 100 independent animals; some records are single cells or pooled material. Hidden cross-accession biological reuse can remain.',
 '- No raw-count rerun, mouse pathway-label validation, new ortholog mapping, model fitting or causal mechanism test was performed. The original cache records the shared ordered 15,165 one-to-one ortholog input and natural log1p(TPM).',
 '', '## Saved evidence and reproduction','',
 '- `../all_hits.csv`, `../frozen_selected_manifest.csv`, `../human_lgg_query_manifest.csv`: exact frozen panels and query specimens.',
 '- `../metadata/all_hits_metadata.csv`, nested JSONL and per-source tables: complete available metadata and provenance.',
 '- `sample_annotation_decisions.csv`: authoritative reviewed GSM input, raw source fragments/hashes, strain/genotype/stage, notes and uncertainty.',
 '- `reviewed_hit_breakdown.csv`, `selected_examples.csv`, `assay_species_review_queue.csv`: readable per-hit classifications and flags.',
 '- Context/material/treatment/exposure summaries and exact 5,000 Hallmark contributions are saved as CSV.',
 '', 'Run `python pipeline/analyze_mouse_lgg_retrieval.py` from the benchmark directory to regenerate the summaries and notebook section from the reviewed input. No retrieval or training is rerun by that command.']
 (O/'METADATA_REVIEW.md').write_text('\n'.join(lines)+'\n')
 (O/'ANNOTATION_GUIDE.md').write_text('The GSM-keyed decision CSV is a source-reviewed input, not an automatic keyword classifier. Tissue context, tumor association, material, treatment, assay and species evidence are separate axes. A WT genotype is not proof of complete animal health; knockout/reporters are not tumor diagnoses. Tumor-infiltrating immune cells remain distinct from malignant cells. Ambiguous protocols and processing conflicts remain in the review queue. Preserve raw evidence, source-record hashes and rank anchors when revising decisions. Summary counts are regenerated from the table, never edited by hand. No pathology or sequence-level species validation is asserted.\n')
 assert all(sha(p)==hashes[str(p.relative_to(B))] for p in inputs)
 qa={'status':'passed','mouse_records':100,'distinct_study_groups':100,'source_species_tags_checked':True,'known_human_origin_study_excluded':not result.series_id.str.contains('GSE208349').any(),'source_record_hashes_and_evidence_match':True,'ranks_and_scores_unchanged':True,'context_counts_sum_to_100':int(tissue.hit_count.sum())==100,'cosine_decomposition_reproduced_atol':1e-12,'clinical_or_sequence_validation_performed':False}
 assert qa['known_human_origin_study_excluded'] and qa['context_counts_sum_to_100']
 (O/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
 (O/'provenance.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':hashes,'script_sha256':sha(__file__),'annotation_method':'Codex review of complete source metadata; explicit curated decisions, no keyword-based tumor classifier','review_scope':'100 frozen mouse records; no post-review reranking','comparison':'Unchanged 514-patient human LGG centroid; predictions from human GTEx-trained head are zero-shot in mouse'},indent=2)+'\n')
 update_notebook()
 print(tissue.to_string(index=False));print(profile.to_string(index=False));print('Reviewed mouse metadata and exact contribution QA passed.')

def update_notebook():
 path=B/'hallmark_retrieval.ipynb';nb=nbformat.read(path,as_version=4);tag='mouse-lgg-study-retrieval'
 nb.cells=[c for c in nb.cells if tag not in c.get('metadata',{}).get('tags',[])]
 md=nbformat.v4.new_markdown_cell('## Cross-species retrieval: human LGG query against mouse ARCHS4\n\nThe unchanged 514-patient human LGG centroid queries the mouse-only reference using the same frozen GTEx-trained 50-Hallmark head. The search retains the highest-ranked sample from each linked study group until 100 groups are represented. Explicit reanalysis and parent/subseries links constrain selection. A recorded human-origin species conflict is excluded with preserved evidence.\n\nThese mouse values are **zero-shot predictions on the human GTEx target scale**, not independently validated mouse pathway scores. Source-reviewed hits include reproductive/germline, olfactory/nasal, CNS neuronal and immune contexts; the tumor-associated example is CT26-derived T cells, not glioma. This frozen setup does not demonstrate glioma-specific cross-species retrieval. Assay preparation and processing/species conflicts are flagged, and training exposure is retained. Full source metadata and review are saved under `results/mouse_lgg_verified_study_retrieval/`.')
 md.metadata['tags']=[tag]
 code=nbformat.v4.new_code_cell("mouse_lgg = Path('results/mouse_lgg_verified_study_retrieval')\nassert json.loads((mouse_lgg / 'qa.json').read_text())['status'] == 'passed'\nassert json.loads((mouse_lgg / 'metadata_review/qa.json').read_text())['status'] == 'passed'\nmouse_hits = pd.read_csv(mouse_lgg / 'all_hits.csv')\nassert len(mouse_hits) == mouse_hits.gsm.nunique() == mouse_hits.study_group_id.nunique() == 100\nassert mouse_hits.organism_ch1.eq('Mus musculus').all()\ndisplay(pd.read_csv(mouse_lgg / 'profile_comparison.csv').round(4))\ndisplay(pd.read_csv(mouse_lgg / 'metadata_review/tissue_summary.csv'))\ndisplay(pd.read_csv(mouse_lgg / 'metadata_review/disease_summary.csv'))\nfrom IPython.display import Image\ndisplay(Image(filename=str(mouse_lgg / 'human_mouse_lgg_profiles.png')))\ndisplay(pd.read_csv(mouse_lgg / 'metadata_review/selected_examples.csv')[['rank','gsm','tissue_context','tumor_status','decision_note']])")
 code.metadata['tags']=[tag]
 position=next((i+1 for i,c in reversed(list(enumerate(nb.cells))) if 'reviewed-hit-metadata' in c.get('metadata',{}).get('tags',[])),len(nb.cells))
 nb.cells[position:position]=[md,code];nbformat.write(nb,path)

if __name__=='__main__':main()
