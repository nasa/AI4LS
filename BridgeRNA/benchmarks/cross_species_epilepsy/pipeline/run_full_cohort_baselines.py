#!/usr/bin/env python3
"""Study-aware raw-expression and PCA-50 baselines for the expanded cohort."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SEED=20260924
def unit(x): return x/max(np.linalg.norm(x),1e-12)
def direction(x,c): return x[c].mean(0)-x[~c].mean(0)
def cosine(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--permutations',type=int,default=1000);a=p.parse_args();b=a.benchmark_root;o=b/'results/full_cohort_whitening'
 pri=pd.read_csv(b/'results/final_primary_manifest.csv');hm=pri.query("species=='human'").sort_values('benchmark_sample_id');mm=pri.query("species=='mouse'").sort_values('benchmark_sample_id')
 h2=pd.read_csv(b/'results/exposure_extension/GSE186334_input_manifest.csv');m2=pd.read_csv(b/'results/exposure_extension/GSE99577_input_manifest.csv')
 hp=pd.read_parquet(b/'processed/human_logical_tpm_bridge_vocab.parquet').loc[hm.matrix_column]
 mp=pd.read_parquet(b/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet').loc[mm.gsm]
 he=pd.read_parquet(b/'work/exposure_extension/processed/GSE186334_bridge_tpm.parquet').loc[h2.biological_unit_id]
 me=pd.read_parquet(b/'work/exposure_extension/processed/GSE99577_bridge_tpm.parquet').loc[m2.gsm]
 assert list(hp.columns)==list(mp.columns)==list(he.columns)==list(me.columns)
 x=np.log1p(np.vstack([hp,he,mp,me]).astype('float64'))
 # indices follow the same frozen block order as the embedding analysis.
 n1=len(hm);n2=len(h2);n3=len(mm);n4=len(m2);offs=[0,n1,n1+n2,n1+n2+n3]
 hs=[('GSE256068',np.arange(0,n1),hm.phenotype.str.contains('epilepsy').to_numpy()),('GSE186334',np.arange(n1,n1+n2),h2.condition.eq('MTLE').to_numpy())]
 ms=[]
 for phase,ids in mm.groupby('phase').groups.items():
  loc=mm.index.get_indexer(ids);ix=offs[2]+loc;c=mm.loc[ids].phenotype.eq('Case').to_numpy();ms.append((f'GSE319769|{mm.loc[ids].model.iloc[0]}|{phase}',ix,c,'GSE319769',mm.loc[ids].model.iloc[0],phase))
 for (model,phase),ids in m2.groupby(['model','phase']).groups.items():
  loc=m2.index.get_indexer(ids);ix=offs[3]+loc;c=m2.loc[ids].condition.eq('case').to_numpy();ms.append((f'GSE99577|{model}|{phase}',ix,c,'GSE99577',model,phase))
 pca=PCA(n_components=50,svd_solver='randomized',random_state=SEED).fit(x); xp=pca.transform(x)
 rng=np.random.default_rng(SEED);rows=[]
 for method,xx in [('raw_log1p_tpm',x),('pca50_log1p_tpm',xp)]:
  hd=unit(sum(unit(direction(xx[ix],c)) for _,ix,c in hs)/len(hs))
  for key,ix,c,study,model,phase in ms:
   md=direction(xx[ix],c);obs=cosine(hd,md);null=[]
   for _ in range(a.permutations):
    hdp=unit(sum(unit(direction(xx[hix],rng.permutation(hc))) for _,hix,hc in hs)/len(hs));null.append(cosine(hdp,direction(xx[ix],rng.permutation(c))))
   null=np.asarray(null);rows.append(dict(analysis='full study-aware',method=method,mouse_direction=key,mouse_study=study,mouse_model=model,mouse_phase=phase,cosine=obs,null_mean=null.mean(),null_sd=null.std(ddof=1),standardized_vs_null=(obs-null.mean())/null.std(ddof=1),permutation_p_one_sided=(1+(null>=obs).sum())/(len(null)+1),n_permutations=len(null),pca_explained_variance=pca.explained_variance_ratio_.sum() if method.startswith('pca') else np.nan))
 pd.DataFrame(rows).to_csv(o/'full_cohort_baseline_comparison.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
