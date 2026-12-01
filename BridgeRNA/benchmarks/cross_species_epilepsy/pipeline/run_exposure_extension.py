#!/usr/bin/env python3
"""Frozen Bridge disease directions for validated exposure-extension cohorts."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT = _RELEASE_ROOT;sys.path.insert(0,str(ROOT))
from bridgerna_benchmark_compat.encode import encode_matrix
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.transform import apply_preprocessing

def cosine(a,b):return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
def direction(x,case):return x[case].mean(0)-x[~case].mean(0)
def unit(x):return x/max(np.linalg.norm(x),1e-12)

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=42);p.add_argument('--permutations',type=int,default=10000);p.add_argument('--bootstrap',type=int,default=5000);a=p.parse_args()
 b=a.benchmark_root;res=b/'results/exposure_extension';emb=b/'embeddings/exposure_extension';emb.mkdir(parents=True,exist_ok=True)
 model,dev=load_expression_performer(a.checkpoint,a.config,15165,a.device)
 studies={}
 for gse in ['GSE186334','GSE99577']:
  meta=pd.read_csv(res/f'{gse}_input_manifest.csv');tpm=pd.read_parquet(b/f'work/exposure_extension/processed/{gse}_bridge_tpm.parquet')
  x=apply_preprocessing(tpm.loc[meta.biological_unit_id if gse=='GSE186334' else meta.gsm].to_numpy('float32'),'log1p_tpm')
  cache=emb/f'{gse}_sample_embeddings.npy'
  if cache.exists(): z=np.load(cache)
  else: z=encode_matrix(model,dev,x,batch_size=4,label=gse);np.save(cache,z)
  studies[gse]=(meta,x,z)
 # Existing strict directions remain byte-for-byte untouched and are reused.
 primary=pd.read_csv(b/'results/final_primary_manifest.csv');he=np.load(b/'embeddings/human_sample_embeddings.npy');me=np.load(b/'embeddings/mouse_sample_embeddings.npy')
 hm=primary.query("species=='human'").sort_values('benchmark_sample_id');mm=primary.query("species=='mouse'").sort_values('benchmark_sample_id')
 hc=hm.phenotype.eq('Mesial temporal lobe epilepsy').to_numpy();vectors=[];members={}
 dh=direction(he,hc);vectors.append(dict(id='human:GSE256068:study-unseen',species='human',study='GSE256068',exposure_category='study-unseen',model='',phase='all',n_control=int((~hc).sum()),n_disease=int(hc.sum()),vector_norm=np.linalg.norm(dh),vector=dh,preprocessing='deposited NCBI TPM'))
 members['human:GSE256068:study-unseen']=(he,hc)
 for phase in ['Acute','Intermediate','Chronic']:
  take=mm.phase.eq(phase).to_numpy();case=mm.loc[take,'phenotype'].eq('Case').to_numpy();d=direction(me[take],case);key=f'mouse:GSE319769:{phase}:study-unseen';vectors.append(dict(id=key,species='mouse',study='GSE319769',exposure_category='study-unseen',model=mm.loc[take,'model'].iloc[0],phase=phase,n_control=int((~case).sum()),n_disease=int(case.sum()),vector_norm=np.linalg.norm(d),vector=d,preprocessing='counts + Ensembl-112 exon-union TPM'));members[key]=(me[take],case)
 # Human exact-seen and complete within-study sensitivity directions.
 meta,x,z=studies['GSE186334'];case=meta.condition.eq('MTLE').to_numpy()
 for label,sel,exposure in [('exact-sample seen',meta.exposure_category.eq('exact-sample seen').to_numpy(),'exact-sample seen'),('full eligible',np.ones(len(meta),bool),'mixed/full')]:
  c=case[sel]
  if c.sum()>=2 and (~c).sum()>=2:
   d=direction(z[sel],c);key=f'human:GSE186334:{label}';vectors.append(dict(id=key,species='human',study='GSE186334',exposure_category=exposure,model='',phase='all',n_control=int((~c).sum()),n_disease=int(c.sum()),vector_norm=np.linalg.norm(d),vector=d,preprocessing='HTSeq counts + Ensembl-71 exon-union TPM; cytoplasmic aliquot'));members[key]=(z[sel],c)
 # Mouse study/model/phase directions, retaining exposure strata and full study groups.
 meta,x,z=studies['GSE99577'];case=meta.condition.eq('case').to_numpy()
 for exposure in ['exact-sample seen','study-seen / sample-unseen','full eligible']:
  base=np.ones(len(meta),bool) if exposure=='full eligible' else meta.exposure_category.eq(exposure).to_numpy()
  for (model_name,phase),idx in meta[base].groupby(['model','phase'],dropna=False).groups.items():
   loc=meta.index.get_indexer(idx);sel=np.zeros(len(meta),bool);sel[loc]=True;c=case[sel]
   if c.sum()<2 or (~c).sum()<2:continue
   d=direction(z[sel],c);exp='mixed/full' if exposure=='full eligible' else exposure;key=f'mouse:GSE99577:{model_name}:{phase}:{exposure}';vectors.append(dict(id=key,species='mouse',study='GSE99577',exposure_category=exp,model=model_name,phase=phase,n_control=int((~c).sum()),n_disease=int(c.sum()),vector_norm=np.linalg.norm(d),vector=d,preprocessing='counts + Ensembl-81 exon-union TPM'));members[key]=(z[sel],c)
 # Study-aware meta-human sensitivity: effective-sample-size weighted unit vectors.
 hv=[v for v in vectors if v['species']=='human' and v['exposure_category'] in ['study-unseen','exact-sample seen']]
 weights=np.array([v['n_control']*v['n_disease']/(v['n_control']+v['n_disease']) for v in hv]);md=unit(np.average(np.stack([unit(v['vector']) for v in hv]),axis=0,weights=weights));vectors.append(dict(id='human:meta:all-eligible',species='human',study='meta(GSE256068,GSE186334)',exposure_category='mixed/full',model='',phase='all',n_control=sum(v['n_control'] for v in hv),n_disease=sum(v['n_disease'] for v in hv),vector_norm=np.nan,vector=md,preprocessing='effective-N weighted mean of unit within-study directions'))
 rows=[]
 for v in vectors:rows.append({k:val for k,val in v.items() if k!='vector'})
 pd.DataFrame(rows).to_csv(res/'study_level_disease_directions.csv',index=False)
 # Pairwise comparisons; vector-shared pairs are not treated as independent.
 rng=np.random.default_rng(a.seed);pairs=[];null_rows=[]
 primary_metrics=pd.read_csv(b/'results/cross_species_direction_metrics.csv').query("method == 'Bridge'").set_index('mouse_phase')
 primary_nulls=pd.read_csv(b/'results/cross_species_permutation_results.csv').query("method == 'Bridge'")
 humans=[v for v in vectors if v['species']=='human'];mice=[v for v in vectors if v['species']=='mouse']
 for h in humans:
  for m in mice:
   obs=cosine(h['vector'],m['vector']);p=np.nan;lo=np.nan;hi=np.nan
   is_frozen_primary=h['id']=='human:GSE256068:study-unseen' and m['study']=='GSE319769'
   if is_frozen_primary:
    frozen=primary_metrics.loc[m['phase']];obs=float(frozen.observed_cosine);p=float(frozen.permutation_p_one_sided);lo=float(frozen.bootstrap_ci_low);hi=float(frozen.bootstrap_ci_high)
    z=primary_nulls[primary_nulls.mouse_phase.eq(m['phase'])]
    null_rows.extend({'human_direction':h['id'],'mouse_direction':m['id'],'permutation':int(row.permutation),'null_type':'phenotype_label','cosine':float(row.cosine)} for row in z.itertuples())
   elif h['id'] in members and m['id'] in members:
    hx,hc=members[h['id']];mx,mc=members[m['id']];nv=[];bv=[]
    hi1=np.flatnonzero(hc);hi0=np.flatnonzero(~hc);mi1=np.flatnonzero(mc);mi0=np.flatnonzero(~mc)
    for rep in range(a.permutations):
     hp=rng.permutation(hc);mp=rng.permutation(mc);nv.append(cosine(direction(hx,hp),direction(mx,mp)))
    p=(1+np.sum(np.asarray(nv)>=obs))/(a.permutations+1)
    for rep in range(a.bootstrap):
     hd=hx[rng.choice(hi1,len(hi1))].mean(0)-hx[rng.choice(hi0,len(hi0))].mean(0);md0=mx[rng.choice(mi1,len(mi1))].mean(0)-mx[rng.choice(mi0,len(mi0))].mean(0);bv.append(cosine(hd,md0))
    lo,hi=np.quantile(bv,[.025,.975])
    null_rows.extend({'human_direction':h['id'],'mouse_direction':m['id'],'permutation':i,'null_type':'phenotype_label','cosine':v} for i,v in enumerate(nv))
   pairs.append({'human_direction':h['id'],'mouse_direction':m['id'],'human_exposure':h['exposure_category'],'mouse_exposure':m['exposure_category'],'mouse_model':m['model'],'mouse_phase':m['phase'],'cosine':obs,'bootstrap_ci_low':lo,'bootstrap_ci_high':hi,'phenotype_permutation_p_one_sided':p})
 pd.DataFrame(pairs).to_csv(res/'exposure_pairwise_bridge_correspondence.csv',index=False);pd.DataFrame(null_rows).to_csv(res/'exposure_bridge_phenotype_nulls.csv.gz',index=False,compression='gzip')
 (res/'exposure_analysis_provenance.json').write_text(json.dumps({'seed':a.seed,'permutations':a.permutations,'bootstrap':a.bootstrap,'alignment':'none','meta_human':'effective-sample-size weighted mean of unit within-study directions','independence_warning':'pairwise cells sharing a human or mouse direction are correlated; no cell-level exposure-effect test is claimed','minimum_per_condition':2},indent=2)+'\n')
 print(pd.DataFrame(pairs).to_string(index=False))
if __name__=='__main__':main()
