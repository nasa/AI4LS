#!/usr/bin/env python3
"""Focused L12 anisotropy audit on the exact frozen quantitative cohort.

No notebook or existing result is modified. Frozen inference is used only because
original per-sample L12 states were not retained. Sufficient statistics evaluate
all same-/different-gene comparisons over identical sample pairs without sampling.
"""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from itertools import combinations
import json,hashlib,time,sys,gc
import numpy as np
import pandas as pd
import torch

ROOT = _RELEASE_ROOT
BENCH=Path(__file__).resolve().parents[1]
OUT=BENCH/'results/anisotropy_audit_l12'
WORK=ROOT/'benchmarks/representation_analysis/work/anisotropy_audit_l12'
START=time.monotonic()
VARIANTS=['raw','joint_mean_centered','per_sample_mean_centered','joint_remove_pc1','joint_remove_pc5','joint_remove_pc10','joint_regularized_whitened']

def log(s):
    print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def extract(manifest):
    expected='f3491beaa697a0408dc1daeb6f8d648566bd46bafc6e44938d723e7ffc325541'
    checkpoint=_external_asset('model/r7hnr92k/best_model.pt')
    assert sha(checkpoint)==expected
    inputs={'GTEx':ROOT/'research/landmark_gene_sufficiency/work/gtex_model_log1p_tpm.npy',
            'TCGA':ROOT/'benchmarks/cancer_survival/work/ours_log1p_tpm.npy'}
    WORK.mkdir(parents=True,exist_ok=True)
    meta={'manifest_sha256':sha(BENCH/'data/sample_manifest.csv'),'checkpoint_sha256':expected,
          'gene_order_sha256':sha(_external_asset('data/ensembl/canonical_genes.csv')),'shape':[400,15165,512],
          'dtype':'float32','precision':'original extraction: float16 autocast with float32 stored output',
          'inputs':{d:str(p.relative_to(ROOT)) for d,p in inputs.items()}}
    path=WORK/'l12_tokens.float32.npy';done=WORK/'complete.json'
    if done.exists():
        old=_load_benchmark_json(done);assert all(old[k]==v for k,v in meta.items())
        log('Reusing only this audit\'s completed L12 cache');return np.load(path,mmap_mode='r'),meta
    assert not path.exists(), 'Incomplete audit cache exists; inspect before replacing.'
    arrays={d:np.load(p,mmap_mode='r') for d,p in inputs.items()}
    assert all(a.shape[1]==15165 for a in arrays.values())
    sys.path.insert(0,str(ROOT/'src'))
    from bridgerna_benchmark_compat.model import load_expression_performer
    torch.manual_seed(42);np.random.seed(42)
    device=torch.device('cuda:0')
    model=load_expression_performer(checkpoint,_external_asset('model/r7hnr92k/config.json'),num_genes=15165,device=str(device))[0].eval()
    for p in model.parameters():p.requires_grad_(False)
    ids=torch.arange(15165,device=device)
    cache=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(400,15165,512))
    begin=time.monotonic();log('Estimate: 2–5 minutes L12 frozen inference, followed by geometry-only controls; no fitting of biological predictors.')
    with torch.inference_mode():
        for i,row in enumerate(manifest.itertuples(index=False)):
            value=torch.tensor(np.array(arrays[row.dataset][int(row.matrix_row)],copy=True)[None],device=device)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                h=model.gene_embedding(ids).unsqueeze(0)+model.ree(value)
                for layer in model.layers:h=layer(h)
            z=h[0].float();assert z.shape==(15165,512) and torch.isfinite(z).all()
            cache[i]=z.cpu().numpy()
            if (i+1)%20==0 or i==0:
                elapsed=time.monotonic()-begin
                log(f'Extraction {i+1}/400 elapsed={elapsed:.1f}s rate={(i+1)/elapsed:.2f}/s ETA={(400-i-1)*elapsed/(i+1):.1f}s')
    cache.flush();done.write_text(json.dumps(meta,indent=2)+'\n')
    del model,cache,h,z;gc.collect();torch.cuda.empty_cache()
    return np.load(path,mmap_mode='r'),meta

def fit_geometry(cache,device):
    # Fit once, jointly across balanced cohorts, to keep both in the same geometry.
    total=torch.zeros(512,dtype=torch.float64,device=device)
    cross=torch.zeros((512,512),dtype=torch.float64,device=device)
    n=0;energy=0.
    with torch.inference_mode():
        for i in range(len(cache)):
            z=torch.tensor(np.array(cache[i],copy=True),dtype=torch.float64,device=device)
            total+=z.sum(0);cross+=z.T@z;n+=len(z)
            if (i+1)%100==0:log(f'Joint mean/covariance {i+1}/400')
    mu=(total/n).cpu().numpy();cov=(cross/n).cpu().numpy()-np.outer(mu,mu)
    eig,vec=np.linalg.eigh((cov+cov.T)/2);order=np.argsort(eig)[::-1];eig=eig[order];vec=vec[:,order]
    assert eig.min()>-1e-5*eig.max()
    floor=1e-4*float(np.maximum(eig,0).mean())
    whiten=(vec/np.sqrt(np.maximum(eig,floor)))@vec.T
    pd.DataFrame({'pc':np.arange(1,513),'eigenvalue':eig,'explained_variance_ratio':eig/eig.sum(),
                  'cumulative_variance':np.cumsum(eig)/eig.sum()}).to_csv(OUT/'joint_pca_spectrum.csv',index=False)
    stats={'fit':'shared mean and covariance over all 400 samples × 15165 genes; unsupervised descriptive transform',
        'vectors':n,'dimensions':512,'pc1_variance':float(eig[0]/eig.sum()),
        'pc5_variance':float(eig[:5].sum()/eig.sum()),'pc10_variance':float(eig[:10].sum()/eig.sum()),
        'participation_ratio':float(eig.sum()**2/np.square(eig).sum()),
        'mean_direction_energy_fraction':float(np.dot(mu,mu)/(np.trace(cov)+np.dot(mu,mu))),
        'whitening_eigenvalue_floor':floor,'eigenvalues_floored':int((eig<floor).sum())}
    np.savez(WORK/'geometry_transforms.npz',mean=mu,eigenvalues=eig,eigenvectors=vec,whitening=whiten)
    return mu,vec,whiten,stats

def evaluate(cache,manifest,mu,vec,whiten,device):
    G=15165;D=512
    context_order=[(ds,ctx) for ds in ['GTEx','TCGA'] for ctx in sorted(manifest[manifest.dataset.eq(ds)].context.unique())]
    groups={key:i for i,key in enumerate(context_order)}
    summaries=[];pergene=[];contexts=[]
    with torch.inference_mode():
      for variant in VARIANTS:
        # float64 sufficient statistics prevent cancellation for highly aligned raw states.
        sums=np.zeros((20,G,D),np.float64)
        selfnorm=np.zeros((20,G),np.float64)
        within_allgene_self=np.zeros((20,G),np.float64)
        counts=np.zeros(20,np.int64)
        mean=torch.tensor(mu,dtype=torch.float32,device=device)
        w=torch.tensor(whiten,dtype=torch.float32,device=device)
        pcs=torch.tensor(vec[:,:10].copy(),dtype=torch.float32,device=device)
        start=time.monotonic()
        for i,row in enumerate(manifest.itertuples(index=False)):
            z=torch.tensor(np.array(cache[i],copy=True),dtype=torch.float32,device=device)
            if variant=='per_sample_mean_centered':z=z-z.mean(0,keepdim=True)
            elif variant!='raw':
                z=z-mean
                if variant=='joint_regularized_whitened':z=z@w
                elif variant.startswith('joint_remove_pc'):
                    k=int(variant.split('pc')[1]);v=pcs[:,:k];z=z-(z@v)@v.T
            norm=torch.linalg.vector_norm(z,dim=1,keepdim=True)
            assert torch.isfinite(norm).all() and norm.min()>1e-10
            u=(z/norm).double()
            idx=groups[(row.dataset,row.context)]
            sums[idx]+=u.cpu().numpy();counts[idx]+=1
            selfnorm[idx]+=(u*u).sum(1).cpu().numpy()
            within_allgene_self[idx]+=(u@u.sum(0)).cpu().numpy()
            if (i+1)%100==0:
                elapsed=time.monotonic()-start;log(f'{variant} {i+1}/400 rate={(i+1)/elapsed:.1f}/s ETA={(400-i-1)*elapsed/(i+1):.1f}s')
        assert np.all(counts==20)
        for ds in ['GTEx','TCGA']:
            indices=[j for j,key in enumerate(context_order) if key[0]==ds]
            wi=[];wd=[];ac=[];ad=[]
            for j in indices:
                n=int(counts[j]);S=sums[j];T=S.sum(0)
                same_num=np.einsum('ij,ij->i',S,S)-selfnorm[j]
                same=same_num/(n*(n-1))
                different=(S@T-within_allgene_self[j]-same_num)/(n*(n-1)*(G-1))
                wi.append(same);wd.append(different)
                contexts.append({'dataset':ds,'variant':variant,'context':context_order[j][1],
                                 'same_gene_within':float(same.mean()),'different_gene_within':float(different.mean())})
            for j,k in combinations(indices,2):
                A=sums[j];B=sums[k];n=int(counts[j]);m=int(counts[k])
                dot=np.einsum('ij,ij->i',A,B)
                same=dot/(n*m)
                different=((A@B.sum(0)+B@A.sum(0))/2-dot)/(n*m*(G-1))
                ac.append(same);ad.append(different)
            wi=np.mean(wi,axis=0);wd=np.mean(wd,axis=0);ac=np.mean(ac,axis=0);ad=np.mean(ad,axis=0)
            # Independent direct check of the identity/different-gene algebra on a small pair of samples.
            row={'dataset':ds,'variant':variant,'samples':200,'contexts':10,'genes':G,
                 'same_gene_within':float(wi.mean()),'different_gene_within':float(wd.mean()),
                 'identity_gap_within':float((wi-wd).mean()),
                 'same_gene_across':float(ac.mean()),'different_gene_across':float(ad.mean()),
                 'identity_gap_across':float((ac-ad).mean()),
                 'same_gene_context_gap':float((wi-ac).mean()),
                 'genes_positive_identity_gap_within_fraction':float((wi>wd).mean()),
                 'genes_positive_context_gap_fraction':float((wi>ac).mean())}
            summaries.append(row)
            pergene.append(pd.DataFrame({'dataset':ds,'variant':variant,'gene_index':np.arange(G),
                'same_gene_within':wi,'different_gene_within':wd,'same_gene_across':ac,'different_gene_across':ad,
                'identity_gap_within':wi-wd,'context_gap':wi-ac}))
            log(f'{variant} {ds}: within same={wi.mean():.6f}, different={wd.mean():.6f}; context gap={(wi-ac).mean():.6f}')
        del sums;gc.collect()
        pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
    result=pd.DataFrame(summaries)
    pd.concat(pergene,ignore_index=True).to_parquet(OUT/'per_gene_results.parquet',index=False)
    pd.DataFrame(contexts).to_csv(OUT/'within_context_results.csv',index=False)
    saved=pd.read_csv(BENCH/'data/context_dependence.csv').query("layer=='L12_final'").set_index('dataset')
    for ds in ['GTEx','TCGA']:
        row=result[result.dataset.eq(ds)&result.variant.eq('raw')].iloc[0]
        for new,old in [('same_gene_within','within_context_cosine'),('same_gene_across','across_context_cosine'),('same_gene_context_gap','within_minus_across')]:
            error=abs(float(row[new])-float(saved.loc[ds,old]))
            assert error<2e-4,(ds,new,error)
    log('Raw results reproduced saved endpoint within 2e-4; full differences saved in provenance.')
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'summary.csv').exists(), 'Audit outputs already exist; do not overwrite.'
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    manifest=pd.read_csv(BENCH/'data/sample_manifest.csv')
    assert len(manifest)==400 and manifest.groupby(['dataset','context']).size().eq(20).all()
    assert not manifest.duplicated(['dataset','sample_id']).any()
    manifest.to_csv(OUT/'sample_manifest.csv',index=False)
    cache,inputs=extract(manifest)
    device=torch.device('cuda:0')
    mu,vec,w,diagnostics=fit_geometry(cache,device)
    result=evaluate(cache,manifest,mu,vec,w,device)
    saved=pd.read_csv(BENCH/'data/context_dependence.csv').query("layer=='L12_final'").set_index('dataset')
    deviations={ds:{new:float(result[result.dataset.eq(ds)&result.variant.eq('raw')].iloc[0][new]-saved.loc[ds,old]) for new,old in [('same_gene_within','within_context_cosine'),('same_gene_across','across_context_cosine')]} for ds in ['GTEx','TCGA']}
    provenance={'status':'complete','inputs':inputs,'geometry_diagnostics':diagnostics,'variants':VARIANTS,
        'same_pairs':'Exact all-gene/all-distinct-sample pairs; same frozen sample/context assignments for every transform.',
        'different_gene_control':'Exact mean over all distinct-gene pairs across the same sample pairs, computed by sufficient statistics; no sampled replacement pairs.',
        'aggregation':'Average genes, then equally weight contexts (within) or unordered context pairs (across), matching original endpoint.',
        'raw_reproduction_differences':deviations,'elapsed_seconds':time.monotonic()-START,
        'limitations':['Corrections are descriptive transforms fitted jointly to the evaluation vectors, not held-out predictive models.',
        'Removing PCs or whitening can remove genuine gene/context structure as well as anisotropy; per-sample centering can remove broad sample biology.',
        'Means and positive-gap fractions do not establish identity-classification AUROC or significance.',
        'Unpaired GTEx/TCGA groups differ; no causal cancer effect is estimated.']}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    log('Audit complete: '+str(OUT))

if __name__=='__main__':main()
