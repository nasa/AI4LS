#!/usr/bin/env python3
"""Fail-fast invariants for the MTLE post-primary extension."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import numpy as np,pandas as pd
b=Path(__file__).resolve().parents[1];r=b/'results';x=r/'exposure_extension'
primary=pd.read_csv(r/'cross_species_direction_metrics.csv').query("method == 'Bridge'").set_index('mouse_phase')
expected={'Acute':.532620,'Intermediate':.275335,'Chronic':.235620}
for phase,value in expected.items():assert np.isclose(primary.loc[phase,'observed_cosine'],value,atol=5e-7)
cohort=pd.read_csv(x/'exposure_cohort_summary.csv');assert cohort.samples.sum()==255
assert cohort.query("species=='human' and exposure_category=='exact-sample seen'").samples.iloc[0]==6
assert cohort.query("species=='mouse' and exposure_category=='exact-sample seen'").samples.iloc[0]==109
ig=pd.read_csv(x/'ig_gene_attributions.csv');assert len(ig)==3*15165 and ig.gene.nunique()==15165
assert np.isfinite(ig[['human_ig','mouse_ig','conserved_ig_score']]).all().all()
qc=pd.read_csv(x/'ig_qc.csv');assert len(qc)==46 and qc.finite.all() and (qc.genes==15165).all()
assert qc.peak_gpu_gib.max()<5 and qc.relative_completeness_error.max()<.02
de=pd.read_csv(x/'de_signature_cross_species.csv');assert set(de.mouse_phase)==set(expected) and (de.genes>13000).all()
for required in ['study_level_disease_directions.csv','exposure_pairwise_bridge_correspondence.csv','de_signature_exposure_cross_species.csv','ig_cross_species_summary.csv','ig_vs_de_regression.csv','ig_pathway_conservation.csv']:
 assert (x/required).is_file(),required
print({'status':'PASS','primary_preserved':True,'exposure_samples':int(cohort.samples.sum()),'ig_rows':len(ig),'ig_qc_profiles':len(qc),'peak_gpu_gib':float(qc.peak_gpu_gib.max()),'max_relative_completeness_error':float(qc.relative_completeness_error.max())})
