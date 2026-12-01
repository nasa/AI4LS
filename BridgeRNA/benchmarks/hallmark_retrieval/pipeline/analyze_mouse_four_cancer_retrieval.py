#!/usr/bin/env python3
"""Validate source-reviewed mouse panels and summarize saved retrieval evidence."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np
import pandas as pd
import nbformat
from summarize_reviewed_hit_metadata import table
B=Path(__file__).resolve().parents[1]
P=B/'results/mouse_four_cancer_study_retrieval'
O=P/'metadata_review'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    inputs=[P/'all_hits.csv',P/'metadata/samples_all_sources.jsonl',P/'frozen_query_profile.csv',P/'retrieved_hallmark_scores.csv',O/'sample_annotation_decisions.csv',O/'frozen_review_anchors.csv',P/'profile_comparison.csv']
    hashes={str(p.relative_to(B)):sha(p) for p in inputs}
    h=pd.read_csv(inputs[0]).fillna('');a=pd.read_csv(inputs[4]).fillna('')
    anchors=pd.read_csv(inputs[5]);assert anchors.equals(h[['query_cancer','rank','gsm']])
    assert len(h)==400 and h.gsm.nunique()==354 and a.gsm.is_unique and set(a.gsm)==set(h.gsm)
    records={r['gsm']:r for r in map(json.loads,inputs[1].open())}
    for r in a.itertuples():
        src=records[r.gsm]['geo_sample']
        assert src['fields']['organism_ch1']==['Mus musculus']
        assert src['record_sha256']==r.source_geo_sha256
        assert all(v==src['fields'].get(k,[]) for k,v in json.loads(r.sample_evidence_json).items())
        assert len(h.query('query_cancer == @r.review_anchor_query and rank == @r.review_anchor_rank and gsm == @r.gsm'))==1
    r=h.merge(a,on='gsm',validate='many_to_one',sort=False)
    assert r[h.columns].equals(h)
    assert not r.series_id.str.contains('GSE208349').any()
    for _,g in h.groupby('query_cancer'):
        assert len(g)==g.gsm.nunique()==g.study_group_id.nunique()==100
    old=pd.read_csv(B/'results/mouse_lgg_verified_study_retrieval/all_hits.csv')
    assert h[h.query_cancer.eq('LGG')].gsm.tolist()==old.gsm.tolist()
    r.to_csv(O/'reviewed_hits.csv',index=False)
    cols=['query_cancer','rank','gsm','series_id','study_group_id','similarity','tissue_family','tissue_context','neoplasm_category','reported_neoplasm','material_type','reported_treatment_or_context','assay_review_flag','species_review_flag','decision_note']
    r[cols].to_csv(O/'reviewed_hit_breakdown.csv',index=False)
    for c,g in r.groupby('query_cancer'):g[cols].to_csv(O/f'{c}_reviewed_hits.csv',index=False)
    summaries={}
    for field,name in [('tissue_family','tissue_family'),('neoplasm_category','neoplasm'),('material_type','material'),('tissue_context','tissue_context')]:
        t=pd.crosstab(r.query_cancer,r[field]);assert t.sum(axis=1).eq(100).all()
        t.to_csv(O/f'{name}_summary.csv');summaries[name]=t.reset_index()
    r.groupby(['query_cancer','split','study_exposure']).size().rename('hit_count').reset_index().to_csv(O/'reference_exposure_summary.csv',index=False)
    r[r.neoplasm_category.eq('Tumor context unresolved')|r.species_review_flag.str.contains('conflict|inconsisten|Human-reference',case=False)][cols].to_csv(O/'review_queue.csv',index=False)
    r[r['rank'].isin([1,15,23,41,45,51,59,71,88,98])][cols].to_csv(O/'selected_examples.csv',index=False)
    q=pd.read_csv(P/'frozen_query_profile.csv').set_index('query_cancer');v=pd.read_csv(P/'retrieved_hallmark_scores.csv')
    assert v[['query_cancer','gsm']].equals(h[['query_cancer','gsm']])
    x=v[q.columns].to_numpy(float);y=q.loc[h.query_cancer].to_numpy(float)
    d=(x/np.linalg.norm(x,axis=1,keepdims=True))*(y/np.linalg.norm(y,axis=1,keepdims=True))
    assert np.allclose(d.sum(1),h.similarity,atol=1e-12,rtol=0)
    out=pd.DataFrame({'query_cancer':np.repeat(h.query_cancer.to_numpy(),50),'rank':np.repeat(h['rank'].to_numpy(),50),'gsm':np.repeat(h.gsm.to_numpy(),50),'hallmark':np.tile(q.columns,400),'signed_cosine_contribution':d.ravel(),'human_query_score':y.ravel(),'mouse_predicted_score':x.ravel()})
    out.to_csv(P/'per_hit_hallmark_contributions.csv',index=False)
    out.groupby(['query_cancer','hallmark']).signed_cosine_contribution.mean().reset_index().to_csv(P/'mean_hallmark_contributions.csv',index=False)
    profile=pd.read_csv(P/'profile_comparison.csv')
    text=['# Mouse-only retrieval for four human cancer queries','', '## Question and protocol','',
    'The unchanged TCGA BRCA, LUAD, HNSC and LGG centroids query the cached mouse reference with the frozen human GTEx-trained 50-Hallmark head. Each panel retains the highest-ranked sample from each linked study group until 100 groups are represented. Study links include shared accessions, explicit reanalyses and inspected parent/subseries relationships. Exact query and selected-sample manifests are saved. The eligible reference contains 429,736 mouse-tagged records after excluding 10 records from human-origin GSE208349. No backbone inference, head training or post-review reranking was performed.','',
    '## Profile agreement','',table(profile.round(6)),'',
    'These correlations compare the query and mean retrieved profile across 50 Hallmark coordinates. They are selection-conditioned descriptive agreement, not diagnostic accuracy or independent validation. The mouse predictions use the human GTEx target scale; mouse pathway activation has not been independently validated.','',
    '## Source-reviewed tissue contexts','',table(summaries['tissue_family']),'',
    '## Neoplasm and host context','',table(summaries['neoplasm']),'',
    'No panel contains an explicitly described query-cognate breast, lung adenocarcinoma, head/neck carcinoma or glioma specimen. BRCA and LUAD include a few hematopoietic neoplasms; tumor-host immune cells and engineered disease models are counted separately. No-neoplasm-described does not mean healthy: developmental stages, genetic perturbations, infections, drug exposures and culture models occur. A cancer-related study title alone does not establish that the selected material is malignant.','',
    '## Interpretation','',
    '- BRCA and HNSC retrieve exclusively immune/hematopoietic preparations; LUAD retrieves 95 such preparations plus four intestinal and one endothelial sample.',
    '- LGG retrieves predominantly reproductive/germline and olfactory/nasal material, with 12 CNS and 15 immune/hematopoietic preparations. Its frozen sample selection is unchanged from the earlier LGG-only analysis.',
    '- Mouse aggregate-profile agreement is weaker than the corresponding human retrieval for all four queries. This setup does not demonstrate cancer-specific cross-species retrieval.',
    '- Shared predicted programs, head calibration across species and reference assay composition are possible explanations; this analysis does not distinguish them or establish a conserved cancer mechanism.',
    '- Zero-shot refers to the human-trained Hallmark head. The backbone included mouse pretraining; training/study exposure is retained per hit.',
    '- One linked study group per hit does not guarantee distinct animals. Across queries, 400 hit records represent 354 unique GSMs. Hidden biological reuse can remain.','',
    '## Source and assay qualifications','',
    '- Full available original ARCHS4 H5 fields, GEO sample/study fields and local SQLite sample records are saved under `../metadata/`; 354 unique GSMs and 551 study records were collected without fetch errors.',
    '- All current GEO sample organism tags are Mus musculus. Known human-origin GSE208349 is excluded with preserved evidence. Some retained mouse-source records have conflicting human-reference processing text; these are flagged rather than silently repaired. No sequence-level species audit was performed.',
    '- The panels contain cultures, engineered models, low-input/single-cell and specialized RNA preparations. Broad material labels are not a fresh-biopsy assertion; exact preparation and treatment fields remain available. No assay-filtered replacement panel was selected after review.',
    '- Annotation decisions are source-reviewed and GSM-keyed, with exact source fragments, source hashes, rank anchors and uncertainty. These are metadata interpretations, not pathology adjudication.','',
    '## Saved evidence','',
    '- `reviewed_hit_breakdown.csv` and per-cancer files: all 400 annotated query-hit records.',
    '- `sample_annotation_decisions.csv`: 354 unique GSM decisions; `frozen_review_anchors.csv`: exact query/rank anchors.',
    '- `review_queue.csv`: unresolved tumor context and species-processing flags; expanded per-hit annotations retain additional assay notes.',
    '- Summary CSVs preserve tissue, neoplasm, material and reference-exposure counts.',
    '- `../per_hit_hallmark_contributions.csv`: 20,000 signed unit-vector products whose 50-coordinate sums reproduce each cosine to absolute tolerance 1e-12. Shared low scores can contribute positively; contributions do not establish pathway activation.',
    '', 'Reproduce summaries with `python pipeline/analyze_mouse_four_cancer_retrieval.py` from the benchmark directory. Existing retrieval and source metadata are read without rerunning models.']
    (O/'METADATA_REVIEW.md').write_text('\n'.join(text)+'\n')
    (O/'ANNOTATION_GUIDE.md').write_text('Use GSM-keyed source-reviewed decisions consistently across queries. Keep tissue, neoplasm, tumor-host context, engineered models, assay and species evidence separate. Preserve exact evidence and hashes; do not infer malignancy from a cancer-study title or health from WT/control labels. Numerical summaries are generated from these decisions. No clinical or sequence validation is asserted.\n')
    assert all(sha(p)==hashes[str(p.relative_to(B))] for p in inputs)
    (O/'qa.json').write_text(json.dumps({'status':'passed','hit_records':400,'unique_gsm':354,'samples_and_study_groups_per_query':100,'source_hashes_and_evidence_match':True,'ranks_and_scores_unchanged':True,'LGG_selection_unchanged':True,'cosine_absolute_tolerance':1e-12},indent=2)+'\n')
    (O/'provenance.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':hashes,'script_sha256':sha(__file__),'annotation_method':'Source-metadata review; GSM-keyed decisions, not keyword tumor classification','limitations':'Metadata interpretation; no pathology or raw-sequence validation; no post-review reranking'},indent=2)+'\n')
    path=B/'hallmark_retrieval.ipynb';nb=nbformat.read(path,as_version=4);tag='mouse-four-cancer-study-retrieval'
    nb.cells=[c for c in nb.cells if not set(c.get('metadata',{}).get('tags',[]))&{tag,'mouse-lgg-study-retrieval'}]
    md=nbformat.v4.new_markdown_cell('## Cross-species retrieval: four human cancer queries against mouse ARCHS4\n\nThe frozen BRCA, LUAD, HNSC and LGG centroids each retrieve 100 mouse samples from 100 linked study groups using the unchanged human GTEx-trained Hallmark head. Across panels, 400 records represent 354 unique GSMs. Mouse predictions are on the human target scale and have not been validated against mouse pathway labels.\n\nBRCA and HNSC hits are immune/hematopoietic preparations; LUAD is similarly dominated by these cells. LGG mainly retrieves reproductive/germline and olfactory/nasal material. Rare hematopoietic neoplasms, engineered disease models and tumor-host immune cells are distinguished in the source-reviewed annotations. No explicitly query-cognate tumor specimen is established. Aggregate profile agreement is weaker than human retrieval for every query. These results do not demonstrate cancer-specific cross-species retrieval, or establish why it is limited.\n\nThe backbone included mouse pretraining. Assay heterogeneity, processing/species conflicts, exposure and metadata uncertainty are retained in `results/mouse_four_cancer_study_retrieval/metadata_review/METADATA_REVIEW.md`. Earlier LGG-only outputs remain preserved.')
    code=nbformat.v4.new_code_cell("mouse = Path('results/mouse_four_cancer_study_retrieval')\nassert json.loads((mouse / 'metadata_review/qa.json').read_text())['status'] == 'passed'\nmouse_hits = pd.read_csv(mouse / 'all_hits.csv')\nfor _, frame in mouse_hits.groupby('query_cancer'):\n    assert len(frame) == frame.gsm.nunique() == frame.study_group_id.nunique() == 100\ndisplay(pd.read_csv(mouse / 'profile_comparison.csv').round(4))\ndisplay(pd.read_csv(mouse / 'metadata_review/tissue_family_summary.csv'))\ndisplay(pd.read_csv(mouse / 'metadata_review/neoplasm_summary.csv'))\nfrom IPython.display import Image\ndisplay(Image(filename=str(mouse / 'human_mouse_profiles.png')))\ndisplay(pd.read_csv(mouse / 'metadata_review/selected_examples.csv')[['query_cancer','rank','gsm','tissue_context','neoplasm_category']])")
    for c in [md,code]:c.metadata['tags']=[tag]
    nb.cells.extend([md,code]);nbformat.write(nb,path)
    print(summaries['neoplasm'].to_string(index=False));print('All-four mouse review QA passed.')
if __name__=='__main__':main()
