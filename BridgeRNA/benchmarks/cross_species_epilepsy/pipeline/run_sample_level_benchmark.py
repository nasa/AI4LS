#!/usr/bin/env python3
"""Frozen Bridge/raw/PCA cross-species MTLE disease-direction benchmark."""

from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse, hashlib, json, platform, sys, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn, torch
from sklearn.decomposition import PCA

ROOT = _RELEASE_ROOT
sys.path.insert(0, str(ROOT))
from bridgerna_benchmark_compat.encode import encode_matrix
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.transform import apply_preprocessing


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''): h.update(x)
    return h.hexdigest()


def cosine(a,b):
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))


def direction(x, case):
    return x[case].mean(0)-x[~case].mean(0)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--benchmark-root',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--bootstrap',type=int,default=5000); ap.add_argument('--permutations',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--device',default='cuda:0'); args=ap.parse_args()
    b=args.benchmark_root; results=b/'results'; embdir=b/'embeddings'; figs=b/'figures'; reports=b/'reports'
    for d in (embdir,figs,reports): d.mkdir(parents=True,exist_ok=True)
    gate=_load_benchmark_json(results/'stage3a_input_provenance.json')
    if gate['status']!='PASS_AFTER_INVESTIGATION': raise RuntimeError(f"Stage 3A gate is {gate['status']}; inference prohibited")
    manifest=pd.read_csv(results/'final_primary_manifest.csv')
    hmeta=manifest[manifest.species.eq('human')].sort_values('benchmark_sample_id').reset_index(drop=True)
    mmeta=manifest[manifest.species.eq('mouse')].sort_values('benchmark_sample_id').reset_index(drop=True)
    htpm=pd.read_parquet(b/'processed/human_logical_tpm_bridge_vocab.parquet').loc[hmeta.gsm]
    mtpm=pd.read_parquet(b/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet').loc[mmeta.gsm]
    mtpm_v49=pd.read_parquet(b/'processed/mouse_gencodev49_tpm_bridge_vocab.parquet').loc[mmeta.gsm]
    assert htpm.shape==(68,15165) and mtpm.shape==(36,15165)
    hx=apply_preprocessing(htpm.to_numpy(np.float32),'log1p_tpm')
    mx=apply_preprocessing(mtpm.to_numpy(np.float32),'log1p_tpm')
    mx49=apply_preprocessing(mtpm_v49.to_numpy(np.float32),'log1p_tpm')

    print('Smoke test: loading frozen model',flush=True)
    model,device=load_expression_performer(args.checkpoint,args.config,15165,args.device)
    smoke=np.vstack([hx[0],mx[0]])
    smoke_emb=encode_matrix(model,device,smoke,batch_size=1,label='human_mouse_smoke')
    assert smoke_emb.shape==(2,512) and np.isfinite(smoke_emb).all()
    np.save(embdir/'smoke_test_embeddings.npy',smoke_emb)
    print('Full frozen inference: 68 human + 36 primary mouse + 36 mouse sensitivity',flush=True)
    he=encode_matrix(model,device,hx,batch_size=4,label='human_primary')
    me=encode_matrix(model,device,mx,batch_size=4,label='mouse_ensembl112_primary')
    me49=encode_matrix(model,device,mx49,batch_size=4,label='mouse_gencodev49_sensitivity')
    for name,x in [('human',he),('mouse',me),('mouse_v49',me49)]:
        assert x.shape[1]==512 and np.isfinite(x).all(); np.save(embdir/f'{name}_sample_embeddings.npy',x)
    pd.DataFrame(he,index=hmeta.gsm).to_parquet(embdir/'human_sample_embeddings.parquet')
    pd.DataFrame(me,index=mmeta.gsm).to_parquet(embdir/'mouse_sample_embeddings.parquet')

    # Identical common measured genes for expression baselines; model retains its established 15,165-token input.
    absent=set(pd.read_csv(results/'bridge_genes_absent_from_primary_matrices.csv').query("species=='human'").bridge_gene)
    common=np.array([g not in absent for g in htpm.columns])
    raw=np.vstack([hx[:,common],mx[:,common]])
    pca=PCA(n_components=50,svd_solver='full').fit(raw)
    pc=pca.transform(raw)
    methods={'Bridge':(he,me),'Raw log1p(TPM)':(hx[:,common],mx[:,common]),'PCA-50':(pc[:68],pc[68:])}
    hcase=hmeta.phenotype.eq('Mesial temporal lobe epilepsy').to_numpy()
    phases=['Acute','Intermediate','Chronic']; rng=np.random.default_rng(args.seed)
    rows=[]; dirs=[]; null_rows=[]; boot_rows=[]

    # Precompute shared fair resamples/permutations across methods.
    hcase_idx=np.where(hcase)[0]; hctl_idx=np.where(~hcase)[0]
    hboots=[(rng.choice(hcase_idx,len(hcase_idx),True),rng.choice(hctl_idx,len(hctl_idx),True)) for _ in range(args.bootstrap)]
    hperms=[rng.permutation(hcase) for _ in range(args.permutations)]
    phase_info={}
    for phase in phases:
        take=mmeta.phase.eq(phase).to_numpy(); case=mmeta.loc[take,'phenotype'].eq('Case').to_numpy(); inds=np.where(take)[0]
        ci=inds[case]; co=inds[~case]
        phase_info[phase]={'take':take,'case':case,'inds':inds,'ci':ci,'co':co,
            'boots':[(rng.choice(ci,len(ci),True),rng.choice(co,len(co),True)) for _ in range(args.bootstrap)],
            'perms':[rng.permutation(case) for _ in range(args.permutations)]}

    for method,(h,m) in methods.items():
        dh=direction(h,hcase); dirs.append({'method':method,'species':'human','phase':'all','n_case':int(hcase.sum()),'n_control':int((~hcase).sum()),'vector_norm':np.linalg.norm(dh),'euclidean_displacement':np.linalg.norm(dh)})
        for phase in phases:
            info=phase_info[phase]; inds=info['inds']; case=info['case']; dm=direction(m[inds],case)
            obs=cosine(dh,dm); angle=np.degrees(np.arccos(np.clip(obs,-1,1)))
            dirs.append({'method':method,'species':'mouse','phase':phase,'n_case':int(case.sum()),'n_control':int((~case).sum()),'vector_norm':np.linalg.norm(dm),'euclidean_displacement':np.linalg.norm(dm)})
            bvals=np.empty(args.bootstrap)
            for i,((hc,hco),(mc,mco)) in enumerate(zip(hboots,info['boots'])):
                bvals[i]=cosine(h[hc].mean(0)-h[hco].mean(0),m[mc].mean(0)-m[mco].mean(0))
                boot_rows.append((method,phase,i,bvals[i]))
            nvals=np.empty(args.permutations)
            for i,(hp,mp) in enumerate(zip(hperms,info['perms'])):
                nvals[i]=cosine(direction(h,hp),direction(m[inds],mp)); null_rows.append((method,phase,i,nvals[i]))
            p=(1+(nvals>=obs).sum())/(args.permutations+1)
            rows.append({'method':method,'mouse_phase':phase,'observed_cosine':obs,'angle_degrees':angle,
                         'human_vector_norm':np.linalg.norm(dh),'mouse_vector_norm':np.linalg.norm(dm),
                         'bootstrap_ci_low':np.quantile(bvals,.025),'bootstrap_ci_high':np.quantile(bvals,.975),
                         'bootstrap_mean':bvals.mean(),'permutation_p_one_sided':p,'null_mean':nvals.mean(),
                         'null_sd':nvals.std(ddof=1),'standardized_vs_null':(obs-nvals.mean())/nvals.std(ddof=1)})
    pd.DataFrame(dirs).to_csv(results/'sample_level_disease_directions.csv',index=False)
    metrics=pd.DataFrame(rows); metrics.to_csv(results/'cross_species_direction_metrics.csv',index=False)
    pd.DataFrame(null_rows,columns=['method','mouse_phase','permutation','cosine']).to_csv(results/'cross_species_permutation_results.csv',index=False)
    pd.DataFrame(boot_rows,columns=['method','mouse_phase','bootstrap','cosine']).to_csv(results/'cross_species_bootstrap_results.csv',index=False)
    metrics.to_csv(results/'baseline_comparison.csv',index=False)

    # Annotation sensitivity in frozen Bridge output/directions.
    s=[]
    for phase in phases:
        info=phase_info[phase]; d1=direction(me[info['inds']],info['case']); d2=direction(me49[info['inds']],info['case'])
        s.append({'phase':phase,'sample_embedding_cosine_mean':np.mean([cosine(a,b) for a,b in zip(me,me49)]),
                  'disease_direction_cosine':cosine(d1,d2),'direction_norm_ensembl112':np.linalg.norm(d1),
                  'direction_norm_gencodev49':np.linalg.norm(d2)})
    pd.DataFrame(s).to_csv(results/'mouse_bridge_annotation_sensitivity.csv',index=False)

    # Compact publication figures.
    colors={'Bridge':'#3b4cc0','Raw log1p(TPM)':'#b40426','PCA-50':'#1a9850'}
    fig,axes=plt.subplots(1,3,figsize=(15,4.3),sharey=True)
    null=pd.DataFrame(null_rows,columns=['method','mouse_phase','permutation','cosine'])
    for ax,phase in zip(axes,phases):
        for method in methods:
            z=null.query('method==@method and mouse_phase==@phase').cosine
            ax.hist(z,bins=50,density=True,alpha=.28,color=colors[method],label=method)
            val=metrics.query('method==@method and mouse_phase==@phase').observed_cosine.iloc[0]
            ax.axvline(val,color=colors[method],lw=2)
        ax.set(title=phase,xlabel='Cross-species disease-direction cosine')
    axes[0].set_ylabel('Permutation density'); axes[-1].legend(frameon=False,fontsize=8)
    fig.tight_layout(); fig.savefig(figs/'observed_vs_null_disease_directions.png',dpi=300); fig.savefig(figs/'observed_vs_null_disease_directions.pdf'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    for j,method in enumerate(methods):
        z=metrics.query('method==@method').set_index('mouse_phase').loc[phases]
        x=np.arange(3)+(j-1)*.18; y=z.observed_cosine.to_numpy(); lo=z.bootstrap_ci_low.to_numpy(); hi=z.bootstrap_ci_high.to_numpy()
        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt='o',capsize=3,label=method,color=colors[method])
    ax.axhline(0,color='black',lw=.7); ax.set(xticks=np.arange(3),xticklabels=phases,ylabel='Human–mouse disease-direction cosine',xlabel='Mouse phase')
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figs/'bridge_raw_pca_comparison.png',dpi=300); fig.savefig(figs/'bridge_raw_pca_comparison.pdf'); plt.close(fig)
    pivot=metrics.pivot(index='method',columns='mouse_phase',values='observed_cosine').reindex(index=list(methods),columns=phases)
    fig,ax=plt.subplots(figsize=(6,3.3)); im=ax.imshow(pivot,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set(xticks=range(3),xticklabels=phases,yticks=range(3),yticklabels=pivot.index)
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{pivot.iloc[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='Cosine'); fig.tight_layout(); fig.savefig(figs/'human_mouse_phase_heatmap.png',dpi=300); fig.savefig(figs/'human_mouse_phase_heatmap.pdf'); plt.close(fig)

    provenance={'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha(args.checkpoint),'config':str(args.config),
        'config_sha256':sha(args.config),'seed':args.seed,'bootstrap_replicates':args.bootstrap,'permutations':args.permutations,
        'preprocessing':'natural log1p(TPM + 1e-12); no vocabulary-mass renormalization','species_embedding':False,
        'cross_species_alignment':'none','pca':'pooled 104 samples, 15141 common genes, global gene centering, no labels, 50 components',
        'pca_explained_variance':float(pca.explained_variance_ratio_.sum()),'python':platform.python_version(),
        'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'torch':torch.__version__,
        'cuda':torch.version.cuda,'device':str(device),'smoke_output_shape':list(smoke_emb.shape)}
    (results/'sample_level_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(metrics.to_string(index=False),flush=True)

if __name__=='__main__': main()
