#!/usr/bin/env python3
"""Cache frozen L0/L1/L6/L12 contextual gene tokens for primary samples."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT = _RELEASE_ROOT;sys.path.insert(0,str(ROOT))
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.transform import apply_preprocessing

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
 b=a.benchmark_root;out=b/'embeddings/contextual';out.mkdir(parents=True,exist_ok=True);manifest=pd.read_csv(b/'results/final_primary_manifest.csv')
 h=manifest[manifest.species.eq('human')].sort_values('benchmark_sample_id');m=manifest[manifest.species.eq('mouse')].sort_values('benchmark_sample_id')
 ht=pd.read_parquet(b/'processed/human_logical_tpm_bridge_vocab.parquet').loc[h.gsm];mt=pd.read_parquet(b/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet').loc[m.gsm]
 x=apply_preprocessing(np.vstack([ht,mt]).astype('float32'),'log1p_tpm');meta=pd.concat([h,m],ignore_index=True);meta.to_csv(out/'sample_order.csv',index=False)
 model,dev=load_expression_performer(a.checkpoint,a.config,15165,a.device);ids=torch.arange(15165,device=dev);layers={'L1':1,'L6':6,'L12':12};shape=(len(x),15165,512)
 arrays={k:np.lib.format.open_memmap(out/f'{k}.float16.npy',mode='w+',dtype='float16',shape=shape) for k in layers}
 with torch.no_grad():
  static=model.gene_embedding(ids).detach().cpu().half().numpy();np.save(out/'L0_static.float16.npy',static)
  start=time.time()
  for i,row in enumerate(x):
   v=torch.from_numpy(row[None]).to(dev)
   with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=dev.type=='cuda'):
    z=model.gene_embedding(ids).unsqueeze(0)+model.ree(v)
    for li,layer in enumerate(model.layers,1):
     z=layer(z)
     for name,n in layers.items():
      if li==n: arrays[name][i]=z[0].detach().cpu().half().numpy()
   for arr in arrays.values():arr.flush()
   print(f'[contextual] {i+1}/{len(x)} elapsed={(time.time()-start)/60:.1f}m',flush=True)
 prov={'samples':len(x),'sample_order':'human then mouse; exact rows in sample_order.csv','layers':['L0','L1','L6','L12'],'dtype':'float16','shape':shape,'checkpoint':str(a.checkpoint),'frozen':True,'species_alignment':'none'}
 (b/'results/contextual_extraction_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
if __name__=='__main__':main()
