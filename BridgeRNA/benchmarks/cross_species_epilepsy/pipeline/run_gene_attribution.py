#!/usr/bin/env python3
"""Integrated-gradients attribution of fixed MTLE disease directions."""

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
from scipy.stats import spearmanr
ROOT = _RELEASE_ROOT;sys.path.insert(0,str(ROOT))
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.transform import apply_preprocessing

def unit(x):return x/max(np.linalg.norm(x),1e-12)
def score(model,x,d):return (model._encode_hidden(x).mean(1)*d).sum(1)
def ig(model,values,direction,dev,steps=16):
 base=torch.zeros((1,len(values)),device=dev);obs=torch.from_numpy(values.astype('float32')).to(dev)[None];d=torch.from_numpy(direction.astype('float32')).to(dev)[None];total=torch.zeros_like(base)
 for start in range(0,steps,4):
  alpha=torch.from_numpy(((np.arange(start,min(start+4,steps),dtype=np.float32)+.5)/steps)).to(dev)[:,None];x=(base+alpha*(obs-base)).requires_grad_(True);s=score(model,x,d.expand(len(x),-1));total+=torch.autograd.grad(s.sum(),x)[0].detach().sum(0,keepdim=True)
 return ((obs-base)*total/steps)[0].detach().cpu().numpy()

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--steps',type=int,default=16);p.add_argument('--device',default='cuda:0');a=p.parse_args();b=a.benchmark_root;res=b/'results';meta=pd.read_csv(res/'final_primary_manifest.csv');h=meta[meta.species.eq('human')].sort_values('benchmark_sample_id');m=meta[meta.species.eq('mouse')].sort_values('benchmark_sample_id')
 ht=pd.read_parquet(b/'processed/human_logical_tpm_bridge_vocab.parquet').loc[h.gsm];mt=pd.read_parquet(b/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet').loc[m.gsm];hx=apply_preprocessing(ht.to_numpy('float32'),'log1p_tpm');mx=apply_preprocessing(mt.to_numpy('float32'),'log1p_tpm');he=np.load(b/'embeddings/human_sample_embeddings.npy');me=np.load(b/'embeddings/mouse_sample_embeddings.npy');genes=ht.columns.to_numpy();model,dev=load_expression_performer(a.checkpoint,a.config,15165,a.device)
 contrasts={};hc=h.phenotype.eq('Mesial temporal lobe epilepsy').to_numpy();contrasts['Human']=(hx,hc,unit(he[hc].mean(0)-he[~hc].mean(0)))
 for phase in ['Acute','Intermediate','Chronic']:
  q=m.phase.eq(phase).to_numpy();case=m.loc[q,'phenotype'].eq('Case').to_numpy();contrasts[phase]=(mx[q],case,unit(me[q][case].mean(0)-me[q][~case].mean(0)))
 effects={};complete=[]
 for name,(x,case,d) in contrasts.items():
  vals=[]
  for role,profile in [('control',x[~case].mean(0)),('disease',x[case].mean(0))]:
   z=ig(model,profile,d,dev,a.steps);vals.append(z)
   with torch.no_grad():
    endpoint=float(score(model,torch.from_numpy(profile)[None].to(dev),torch.from_numpy(d).to(dev)[None]).item())
    baseline=float(score(model,torch.zeros((1,len(profile)),device=dev),torch.from_numpy(d).to(dev)[None]).item())
   complete.append({'contrast':name,'role':role,'endpoint_minus_baseline':endpoint-baseline,'attribution_sum':z.sum(),'completeness_delta':z.sum()-(endpoint-baseline)})
   print(f'[IG] {name} {role}',flush=True)
  effects[name]=vals[1]-vals[0]
 rows=[];summary=[];de={'Human':hx[hc].mean(0)-hx[~hc].mean(0)}
 for phase in ['Acute','Intermediate','Chronic']:
  q=m.phase.eq(phase).to_numpy();case=m.loc[q,'phenotype'].eq('Case').to_numpy();de[phase]=mx[q][case].mean(0)-mx[q][~case].mean(0)
  ha,ma=effects['Human'],effects[phase];hr=np.argsort(np.argsort(-np.abs(ha)))+1;mr=np.argsort(np.argsort(-np.abs(ma)))+1
  for i,g in enumerate(genes):
   cat='shared_top100' if hr[i]<=100 and mr[i]<=100 and np.sign(ha[i])==np.sign(ma[i]) else ('discordant_top100' if hr[i]<=100 and mr[i]<=100 else ('human_top100' if hr[i]<=100 else ('mouse_top100' if mr[i]<=100 else 'other')))
   rows.append({'gene':g,'mouse_phase':phase,'human_attribution_change':ha[i],'mouse_attribution_change':ma[i],'human_abs_rank':hr[i],'mouse_abs_rank':mr[i],'attribution_category':cat,'human_de_log1p_tpm':de['Human'][i],'mouse_de_log1p_tpm':de[phase][i]})
  summary.append({'mouse_phase':phase,'attribution_spearman':spearmanr(ha,ma).statistic,'signed_top100_overlap':sum((hr<=100)&(mr<=100)&(np.sign(ha)==np.sign(ma))),'discordant_top100_overlap':sum((hr<=100)&(mr<=100)&(np.sign(ha)!=np.sign(ma))),'human_attribution_vs_de_spearman':spearmanr(np.abs(ha),np.abs(de['Human'])).statistic,'mouse_attribution_vs_de_spearman':spearmanr(np.abs(ma),np.abs(de[phase])).statistic})
 pd.DataFrame(rows).to_csv(res/'gene_attribution_results.csv',index=False);pd.DataFrame(summary).to_csv(res/'gene_attribution_summary.csv',index=False);pd.DataFrame(complete).to_csv(res/'gene_attribution_completeness.csv',index=False)
 (res/'gene_attribution_provenance.json').write_text(json.dumps({'method':'midpoint Riemann integrated gradients','steps':a.steps,'baseline':'all-zero log1p(TPM)','target':'dot(mean pooled sample embedding, within-species unit disease direction)','input_unit':'condition centroid','threshold_use':'Top100 only for descriptive overlap; no inferential conservation labels'},indent=2)+'\n');print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
