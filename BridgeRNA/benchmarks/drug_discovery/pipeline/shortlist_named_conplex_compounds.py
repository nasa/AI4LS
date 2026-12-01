#!/usr/bin/env python3
"""Readable, explicitly post-scoring shortlist; preserve complete screen unchanged."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import json,hashlib
import pandas as pd
B=Path(__file__).resolve().parents[1];OUT=B/'results/conplex_full_chembl'
def main():
 source=OUT/'ranked_predictions.csv';d=pd.read_csv(source)
 named=d[d.compound.notna()&d.compound.str.strip().ne('')&~d.compound.eq(d.chembl_id)&~d.compound.str.startswith('CHEMBL')].copy()
 named['named_panel_rank']=named.groupby('gene').conplex_score.rank(method='min',ascending=False).astype(int)
 named=named.sort_values(['gene','named_panel_rank','chembl_id']);named.to_csv(OUT/'named_compounds_ranked.csv',index=False)
 shortlist=named.groupby('gene',sort=False).head(1).copy();assert len(shortlist)==9 and shortlist.gene.nunique()==9
 shortlist.to_csv(OUT/'named_compound_shortlist.csv',index=False)
 (OUT/'named_shortlist_provenance.json').write_text(json.dumps({'source':'ranked_predictions.csv','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rule':'Retain ChEMBL preferred names distinct from ChEMBL identifiers, including development names; select descending ConPLex score within gene, ties by ChEMBL identifier.','post_scoring_presentation_filter':True,'named_gene_compound_pairs':len(named),'genes':9,'model_rerun':False,'limitations':['Preferred names improve readability, not experimental support, approval status or therapeutic efficacy.','Associated candidate sets retain exact-protein and family/complex records; compound selection does not establish direct binding.','Full rankings, scores, activity records and negative evidence remain preserved alongside.']},indent=2)+'\n')
 print(shortlist[['gene','compound','predicted_rank']].to_string(index=False))
if __name__=='__main__':main()
