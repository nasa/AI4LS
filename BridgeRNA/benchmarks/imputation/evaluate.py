"""Seeded masked-only reconstruction audit for an explicitly supplied cohort.

This portable evaluator does not recreate the historical cohort or third-party
model comparisons. It saves every sample/seed metric and the exact masks.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from bridgerna import from_pretrained,predict,vocabulary
from bridgerna.inference.reconstruction import score_masked_rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--matrix',required=True);p.add_argument('--genes',required=True);p.add_argument('--samples',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--ratios',type=float,nargs='+',default=[.15,.3,.5,.7,.9,1.]);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--training-mean',help='Optional per-gene mean in the same target space, from a separate training cohort');a=p.parse_args()
 x=np.load(a.matrix,allow_pickle=False);ids=json.loads(Path(a.samples).read_text());genes=json.loads(Path(a.genes).read_text());assert genes==vocabulary()
 assert len(set(a.seeds))==len(a.seeds) and len(set(a.ratios))==len(a.ratios)
 assert x.ndim==2 and x.shape==(len(ids),len(genes)) and len(ids)==len(set(ids)) and len(ids)>0
 assert np.isfinite(x).all() and (x>=0).all() and all(0<r<=1 for r in a.ratios)
 o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
 if any(o.iterdir()):raise ValueError('Use a new empty output directory to preserve prior analyses')
 model=from_pretrained(a.bundle,device=a.device);rows=[];started=time.monotonic();total=len(a.seeds)*len(a.ratios);done=0
 baseline=np.load(a.training_mean,allow_pickle=False) if a.training_mean else None
 if baseline is not None:assert baseline.shape==(len(genes),) and np.isfinite(baseline).all()
 with (o/'run.log').open('w') as log:
  def emit(s):print(s,flush=True);log.write(s+'\n');log.flush()
  emit(f'Starting {total} conditions × {len(x)} samples; time depends on device. No model training.')
  for ratio in a.ratios:
   for seed in a.seeds:
    rng=np.random.default_rng(seed);mask=np.zeros(x.shape,bool);count=max(1,int(x.shape[1]*ratio))
    for i in range(len(x)):mask[i,rng.choice(x.shape[1],count,replace=False)]=True
    masked=x.copy();masked[mask]=-10;pred=predict(model,masked)
    stem=f'r{ratio:g}_s{seed}';np.savez_compressed(o/f'{stem}_audit.npz',mask=mask,predictions=pred)
    for method,values in [('BRIDGE',pred)]+([('training_gene_mean',np.broadcast_to(baseline,x.shape))] if baseline is not None else []):
     for i,sample in enumerate(ids):
      pe,sp,ms=score_masked_rows(x[i:i+1],values[i:i+1],np.flatnonzero(mask[i]))
      rows.append(dict(sample_id=sample,method=method,mask_ratio=ratio,seed=seed,masked_genes=count,pearson=pe[0],spearman=sp[0],mse=ms[0]))
    done+=1;elapsed=time.monotonic()-started;emit(f'Completed {done}/{total}; elapsed={elapsed:.1f}s; ETA={elapsed/done*(total-done):.1f}s')
 data=pd.DataFrame(rows);data.to_csv(o/'per_sample.csv',index=False)
 data.groupby(['method','mask_ratio','seed'])[['pearson','spearman','mse']].count().to_csv(o/'defined_sample_counts.csv')
 per=data.groupby(['method','mask_ratio','seed'])[['pearson','spearman','mse']].mean();per.to_csv(o/'per_seed.csv')
 per.groupby(['method','mask_ratio']).agg(['mean','std','count']).to_csv(o/'summary.csv')
 paths=[a.matrix,a.genes,a.samples]+([a.training_mean] if a.training_mean else [])
 sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
 (o/'provenance.json').write_text(json.dumps(dict(inputs={Path(f).name:sha(f) for f in paths},samples=ids,genes=genes,ratios=a.ratios,seeds=a.seeds,target='natural log1p(TPM)',endpoint='per-sample across masked genes only',mask_policy='exact floor count; RNG consumed in manifest sample order',uncertainty='sample mean per seed, SD across seed means; undefined correlations retained as NaN',limitations='Not a claim of independent pretraining exposure or a reproduction of the historical TCGA/BulkFormer comparison'),indent=2)+'\n')
if __name__=='__main__':main()
