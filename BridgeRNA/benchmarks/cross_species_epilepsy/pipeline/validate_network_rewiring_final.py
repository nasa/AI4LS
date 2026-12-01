#!/usr/bin/env python3
"""Validate and summarize saved final network-rewiring outputs."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);a=p.parse_args();root=a.benchmark_root.resolve();r=root/'results/network_final'
 state=pd.read_csv(r/'state_network_summary.csv');met=pd.read_csv(r/'rewiring_conservation_metrics.csv');mod=pd.read_csv(r/'module_preservation.csv');within=pd.read_csv(r/'within_species_module_stability.csv');mr=pd.read_csv(r/'module_rewiring_concordance.csv');fun=pd.read_csv(r/'edge_functional_validation.csv');en=pd.read_csv(r/'module_functional_enrichment.csv.gz');edges=pd.read_parquet(r/'state_edge_lists.parquet')
 assert len(state)==24 and set(state.method)=={'Bridge contextual L12','Pearson coexpression','Spearman coexpression'}
 assert len(met)==9 and met[['cosine','top_edge_jaccard']].apply(lambda z:np.isfinite(z).all()).all()
 assert edges.duplicated(['method','state','gene_A','gene_B']).sum()==0
 assert (edges.gene_A!=edges.gene_B).all() and edges.weight.notna().all()
 assert set(met.phase)=={'Acute','Intermediate','Chronic'}
 # Compact method-level view without averaging away phase-level results.
 rows=[]
 for method in met.method.unique():
  q=met[met.method==method];f=fun[(fun.edge_set.str.startswith(method))&fun.edge_set.str.contains('top_rewiring_union')];e=en[en.method==method]
  rows.append({'method':method,'state_edges_min':int(state[state.method==method].edges.min()),'state_edges_max':int(state[state.method==method].edges.max()),
   'rewiring_cosine_min':q.cosine.min(),'rewiring_cosine_max':q.cosine.max(),'top1000_overlap_edges_total':int(q.overlap_edges.sum()),
   'disease_module_ami_mean':mod[mod.method==method].disease_module_adjusted_mutual_information.mean(),'within_species_module_ami_mean':within[within.method==method].adjusted_mutual_information.mean(),
   'module_rewiring_cosine_mean':mr[mr.method==method].module_rewiring_cosine.mean(),'significant_module_terms':int((e.q<.05).sum()),
   'top_rewiring_functional_tests_q05':int((f.q<.05).sum()),'top_rewiring_functional_tests_total':len(f)})
 pd.DataFrame(rows).to_csv(r/'network_method_summary.csv',index=False)
 qc={'status':'PASS','states':len(state),'methods':len(state.method.unique()),'phases':len(met.phase.unique()),'state_edges':len(edges),'genes_expected':15165,
     'duplicate_state_edges':0,'self_edges':0,'finite_weights':True,'rewiring_comparisons':len(met),'null_permutations_per_comparison':500,
     'module_assignment_rows':sum(len(chunk) for chunk in pd.read_csv(r/'module_assignments.csv.gz',chunksize=100000)),
     'upstream_inference_rerun':False}
 (r/'qc_summary.json').write_text(json.dumps(qc,indent=2)+'\n');print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(qc,indent=2))
if __name__=='__main__':main()
