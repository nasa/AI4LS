#!/usr/bin/env python3
"""Gene-level cross-species contextual shifts with explicit permutation nulls."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import norm

def bh(p):
 p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def unitcos(a,b):return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-12)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--benchmark-root',type=Path,required=True);ap.add_argument('--permutations',type=int,default=250);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
 b=a.benchmark_root;res=b/'results';ctx=b/'embeddings/contextual';meta=pd.read_csv(ctx/'sample_order.csv');genes=pd.read_csv(b.parents[1]/'data/ensembl/canonical_genes.csv').sort_values('token_id').gene_symbol.astype(str).to_numpy();rng=np.random.default_rng(a.seed);dev=torch.device(a.device if torch.cuda.is_available() else 'cpu')
 h=meta.species.eq('human').to_numpy();hc=meta.loc[h,'phenotype'].eq('Mesial temporal lobe epilepsy').to_numpy();phases=['Acute','Intermediate','Chronic'];allrows=[];summary=[]
 # L0 is sample-invariant by definition and has no disease shift.
 for phase in phases:
  summary.append({'layer':'L0','mouse_phase':phase,'genes':len(genes),'mean_gene_cosine':np.nan,'conserved':0,'discordant':0,'human_specific':0,'mouse_specific':0,'unresolved':len(genes),'note':'sample-invariant static identity embedding; disease shift undefined'})
 for layer in ['L1','L6','L12']:
  arr=np.load(ctx/f'{layer}.float16.npy',mmap_mode='r');H=torch.from_numpy(np.asarray(arr[h],dtype=np.float32)).to(dev)
  dh=H[torch.from_numpy(hc).to(dev)].mean(0)-H[torch.from_numpy(~hc).to(dev)].mean(0);hn=dh.norm(dim=1)
  # Human label-null norm moments.
  hs=torch.zeros_like(hn);hss=torch.zeros_like(hn)
  for _ in range(a.permutations):
   lab=rng.permutation(hc);d=H[torch.from_numpy(lab).to(dev)].mean(0)-H[torch.from_numpy(~lab).to(dev)].mean(0);z=d.norm(dim=1);hs+=z;hss+=z*z
  hm=hs/a.permutations;hsd=(hss/a.permutations-hm*hm).clamp_min(1e-12).sqrt();hp=norm.sf(((hn-hm)/hsd).cpu().numpy());hq=bh(hp)
  del H
  for phase in phases:
   mask=(meta.species.eq('mouse')&meta.phase.eq(phase)).to_numpy();lab=meta.loc[mask,'phenotype'].eq('Case').to_numpy();M=torch.from_numpy(np.asarray(arr[mask],dtype=np.float32)).to(dev);tl=torch.from_numpy(lab).to(dev)
   dm=M[tl].mean(0)-M[~tl].mean(0);mn=dm.norm(dim=1);obs=unitcos(dh,dm)
   ms=torch.zeros_like(mn);mss=torch.zeros_like(mn)
   for _ in range(a.permutations):
    lp=rng.permutation(lab);d=M[torch.from_numpy(lp).to(dev)].mean(0)-M[torch.from_numpy(~lp).to(dev)].mean(0);z=d.norm(dim=1);ms+=z;mss+=z*z
   mm=ms/a.permutations;msd=(mss/a.permutations-mm*mm).clamp_min(1e-12).sqrt();mp=norm.sf(((mn-mm)/msd).cpu().numpy());mq=bh(mp)
   # Gene-identity null: preserve each species' shifts, break ortholog identity.
   cs=torch.zeros_like(obs);css=torch.zeros_like(obs)
   for _ in range(a.permutations):
    perm=torch.from_numpy(rng.permutation(len(genes))).to(dev);z=unitcos(dh,dm[perm]);cs+=z;css+=z*z
   cm=cs/a.permutations;csd=(css/a.permutations-cm*cm).clamp_min(1e-12).sqrt();z=((obs-cm)/csd).cpu().numpy();cp=2*norm.sf(np.abs(z));cq=bh(cp)
   ov=obs.cpu().numpy();hnv=hn.cpu().numpy();mnv=mn.cpu().numpy();category=np.full(len(genes),'unresolved',object)
   both=(hq<.05)&(mq<.05)&(cq<.05);category[both&(ov>0)]='conserved';category[both&(ov<0)]='discordant'
   category[(hq<.05)&(mq>=.2)&(mnv<=mm.cpu().numpy()+1.645*msd.cpu().numpy())]='human-specific'
   category[(mq<.05)&(hq>=.2)&(hnv<=hm.cpu().numpy()+1.645*hsd.cpu().numpy())]='mouse-specific'
   q=pd.DataFrame({'gene':genes,'layer':layer,'mouse_phase':phase,'contextual_shift_cosine':ov,'correspondence_z':z,'correspondence_p':cp,'correspondence_q':cq,'human_shift_norm':hnv,'human_shift_p':hp,'human_shift_q':hq,'mouse_shift_norm':mnv,'mouse_shift_p':mp,'mouse_shift_q':mq,'category':category})
   allrows.append(q);counts=q.category.value_counts();summary.append({'layer':layer,'mouse_phase':phase,'genes':len(q),'mean_gene_cosine':q.contextual_shift_cosine.mean(),'conserved':int(counts.get('conserved',0)),'discordant':int(counts.get('discordant',0)),'human_specific':int(counts.get('human-specific',0)),'mouse_specific':int(counts.get('mouse-specific',0)),'unresolved':int(counts.get('unresolved',0)),'note':'FDR<0.05 correspondence and shift-support rules; specificity also requires practical-null equivalence'})
   del M,dm
 out=pd.concat(allrows,ignore_index=True);out.to_parquet(res/'contextual_gene_shift_metrics.parquet',index=False);out.to_csv(res/'contextual_gene_shift_metrics.csv',index=False)
 out[['gene','layer','mouse_phase','category','contextual_shift_cosine','correspondence_q','human_shift_q','mouse_shift_q']].to_csv(res/'gene_conservation_results.csv',index=False)
 pd.DataFrame(summary).to_csv(res/'contextual_gene_shift_summary.csv',index=False)
 (res/'contextual_gene_shift_provenance.json').write_text(json.dumps({'permutations':a.permutations,'seed':a.seed,'shift_support_null':'phenotype-label permutation within human study or mouse phase','correspondence_null':'mouse gene-identity permutation preserving fixed shift vectors','multiple_testing':'BH within layer and phase','categories':'conserved/discordant require both shift q<.05 and correspondence q<.05; specific requires one shift q<.05 and other q>=.2 plus norm below one-sided 95% label-null bound'},indent=2)+'\n')
 print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
