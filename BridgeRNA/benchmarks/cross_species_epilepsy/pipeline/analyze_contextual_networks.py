#!/usr/bin/env python3
"""Stable sample-occurrence contextual kNN networks and rewiring conservation."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import rankdata
G=15165
def topk(z,dev,k=10,block=512,center_across_genes=True):
 z=torch.from_numpy(z.astype('float32')).to(dev)
 if center_across_genes:z=z-z.mean(0,keepdim=True)
 z=torch.nn.functional.normalize(z,dim=1);nbr=[];wei=[]
 for a in range(0,G,block):
  s=z[a:a+block]@z.T;r=torch.arange(len(s),device=dev);s[r,torch.arange(a,a+len(s),device=dev)]=-torch.inf;v,i=torch.topk(s,k);nbr.append(i.cpu().numpy());wei.append(v.cpu().numpy())
 return np.vstack(nbr),np.vstack(wei)
def profile(n,w,k=10):
 src=np.repeat(np.arange(G),k);dst=n[:,:k].ravel();val=w[:,:k].ravel();a=np.minimum(src,dst);b=np.maximum(src,dst);code=a.astype('int64')*G+b;order=np.argsort(code);code=code[order];val=val[order];u,start=np.unique(code,return_index=True);return u,np.maximum.reduceat(val,start)
def stable_state(indices,arr,dev,k=10):
 codes=[];vals=[]
 for n,i in enumerate(indices,1):
  c,v=profile(*topk(np.asarray(arr[i],dtype='float32'),dev,k),k);codes.append(c);vals.append(v);print(f' graph sample {n}/{len(indices)}',flush=True)
 c=np.concatenate(codes);v=np.concatenate(vals);o=np.argsort(c);c=c[o];v=v[o];u,start,count=np.unique(c,return_index=True,return_counts=True);mean=np.add.reduceat(v,start)/count;keep=count>=int(np.ceil(len(indices)/2));return u[keep],mean[keep].astype('float32'),count[keep]/len(indices)
def delta(a,b):
 c=np.union1d(a[0],b[0]);x=np.zeros(len(c));x[np.searchsorted(c,a[0])]=a[1];x[np.searchsorted(c,b[0])]-=b[1];return c,x
def compare(a,b):
 c=np.union1d(a[0],b[0]);x=np.zeros(len(c));y=np.zeros(len(c));x[np.searchsorted(c,a[0])]=a[1];y[np.searchsorted(c,b[0])]=b[1];den=np.linalg.norm(x)*np.linalg.norm(y);topx=set(c[np.argsort(-abs(x))[:1000]]);topy=set(c[np.argsort(-abs(y))[:1000]]);return float(x@y/den if den else np.nan),len(topx&topy)/len(topx|topy),c,x,y
def coexpression(x,method,dev,k=10):
 if method=='spearman':x=np.apply_along_axis(rankdata,0,x)
 z=x.T.astype('float32');z-=z.mean(1,keepdims=True);sd=np.linalg.norm(z,axis=1,keepdims=True);z/=np.maximum(sd,1e-12);return profile(*topk(z,dev,k,center_across_genes=False),k)
def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--k',type=int,default=10);a=p.parse_args();b=a.benchmark_root;res=b/'results';ctx=b/'embeddings/contextual';dev=torch.device(a.device if torch.cuda.is_available() else 'cpu');meta=pd.read_csv(ctx/'sample_order.csv');arr=np.load(ctx/'L12.float16.npy',mmap_mode='r');genes=pd.read_csv(b.parents[1]/'data/ensembl/canonical_genes.csv').sort_values('token_id').gene_symbol.astype(str).to_numpy()
 states={'human_control':np.where((meta.species=='human')&(meta.phenotype=='Normal control'))[0],'human_MTLE':np.where((meta.species=='human')&(meta.phenotype=='Mesial temporal lobe epilepsy'))[0]}
 for phase in ['Acute','Intermediate','Chronic']:
  states[f'mouse_{phase}_control']=np.where((meta.species=='mouse')&(meta.phase==phase)&(meta.phenotype=='Control'))[0];states[f'mouse_{phase}_epilepsy']=np.where((meta.species=='mouse')&(meta.phase==phase)&(meta.phenotype=='Case'))[0]
 graphs={};manifest=[]
 for name,idx in states.items():
  print('state',name,len(idx),flush=True);graphs[name]=stable_state(idx,arr,dev,a.k);manifest.append({'state':name,'samples':len(idx),'stable_edges':len(graphs[name][0]),'k':a.k,'minimum_sample_occurrence':.5})
 hd=delta(graphs['human_MTLE'][:2],graphs['human_control'][:2]);rows=[];edge_rows=[]
 for phase in ['Acute','Intermediate','Chronic']:
  md=delta(graphs[f'mouse_{phase}_epilepsy'][:2],graphs[f'mouse_{phase}_control'][:2]);cos,jac,c,x,y=compare(hd,md);rows.append({'network_method':'Bridge contextual L12','mouse_phase':phase,'rewiring_cosine':cos,'top1000_edge_jaccard':jac,'human_edges':len(hd[0]),'mouse_edges':len(md[0])})
  order=np.argsort(-np.maximum(abs(x),abs(y)))[:5000]
  for rank,q in enumerate(order,1):
   code=int(c[q]);i,j=divmod(code,G);cat='conserved' if x[q]*y[q]>0 and x[q]!=0 and y[q]!=0 else ('discordant' if x[q]*y[q]<0 else ('human-specific' if x[q]!=0 else 'mouse-specific'))
   edge_rows.append({'mouse_phase':phase,'rank':rank,'gene_A':genes[i],'gene_B':genes[j],'human_rewiring':x[q],'mouse_rewiring':y[q],'category':cat})
 # Matched expression coexpression controls.
 ht=pd.read_parquet(b/'processed/human_logical_tpm_bridge_vocab.parquet');mt=pd.read_parquet(b/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet');order=meta.gsm.tolist();X=np.log1p(pd.concat([ht,mt]).loc[order].to_numpy())
 for method in ['pearson','spearman']:
  hg={name:coexpression(X[idx],method,dev,a.k) for name,idx in states.items()};hdelta=delta(hg['human_MTLE'],hg['human_control'])
  for phase in ['Acute','Intermediate','Chronic']:
   md=delta(hg[f'mouse_{phase}_epilepsy'],hg[f'mouse_{phase}_control']);cos,jac,*_=compare(hdelta,md);rows.append({'network_method':method.capitalize()+' coexpression','mouse_phase':phase,'rewiring_cosine':cos,'top1000_edge_jaccard':jac,'human_edges':len(hdelta[0]),'mouse_edges':len(md[0])})
 pd.DataFrame(manifest).to_csv(res/'contextual_network_state_summary.csv',index=False);pd.DataFrame(rows).to_csv(res/'network_conservation_results.csv',index=False);pd.DataFrame(edge_rows).to_csv(res/'network_rewiring_edges.csv',index=False)
 (res/'network_conservation_provenance.json').write_text(json.dumps({'layer':'L12','graph':'per-sample mean-centered cosine union-kNN','k':a.k,'state_stability':'edge must occur in at least 50% of biological samples in state','rewiring':'stable disease graph weight minus stable matched-control graph weight','cross_species':'sparse weighted edge-delta cosine; no joint graph or alignment','controls':['Pearson','Spearman'],'edge_categories':'descriptive among top 5000 union-ranked edges; not inferential'},indent=2)+'\n');print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
