#!/usr/bin/env python3
"""Post-primary, phenotype-blind sample-embedding covariance diagnostics.

This script never changes the prespecified primary outputs.  It reuses frozen
embeddings, builds contrasts within study/model first, and writes into the
dedicated full_cohort_whitening namespace.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.covariance import LedoitWolf
from statsmodels.stats.multitest import multipletests

SEED = 20260924
PHASE_ORDER = ["Hyperacute", "Acute", "Intermediate", "Chronic"]


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-12)


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def direction(x, case):
    return x[case].mean(0) - x[~case].mean(0)


def eta2(x, labels):
    x = np.asarray(x); labels = np.asarray(labels)
    den = np.sum((x - x.mean()) ** 2)
    if den <= 0: return np.nan
    return float(sum(np.sum(labels == g) * (x[labels == g].mean() - x.mean()) ** 2
                     for g in np.unique(labels)) / den)


def load_data(b):
    pri = pd.read_csv(b / "results/final_primary_manifest.csv")
    hm = pri.query("species == 'human'").sort_values("benchmark_sample_id").copy()
    mm = pri.query("species == 'mouse'").sort_values("benchmark_sample_id").copy()
    hm["study"] = "GSE256068"; hm["condition"] = np.where(hm.phenotype.str.contains("epilepsy"), "case", "control")
    mm["study"] = "GSE319769"; mm["condition"] = mm.phenotype.str.lower()
    hm["sample_id"] = hm.benchmark_sample_id; mm["sample_id"] = mm.benchmark_sample_id
    hm["subregion"] = "whole hippocampal surgical specimen"; mm["subregion"] = "hippocampus"
    hm["source"] = "NCBI-generated deposited TPM"; mm["source"] = "HTSeq counts + Ensembl-112 exon-union TPM"
    h2 = pd.read_csv(b / "results/exposure_extension/GSE186334_input_manifest.csv")
    m2 = pd.read_csv(b / "results/exposure_extension/GSE99577_input_manifest.csv")
    h2["study"] = "GSE186334"; m2["study"] = "GSE99577"
    h2["sample_id"] = h2.biological_unit_id; h2["condition"] = h2.condition.replace({"MTLE":"case"})
    m2["sample_id"] = m2.gsm
    h2["source"] = "HTSeq counts + Ensembl-71 exon-union TPM (cytoplasm)"
    m2["source"] = "counts + Ensembl-81 exon-union TPM"
    keep = ["species","sample_id","study","condition","exposure_category","tissue","subregion","model","phase","sex","source"]
    for d in [hm,mm,h2,m2]:
        for c in keep:
            if c not in d: d[c] = ""
    meta = pd.concat([hm[keep],h2[keep],mm[keep],m2[keep]], ignore_index=True).fillna("")
    z = np.vstack([
        np.load(b / "embeddings/human_sample_embeddings.npy"),
        np.load(b / "embeddings/exposure_extension/GSE186334_sample_embeddings.npy"),
        np.load(b / "embeddings/mouse_sample_embeddings.npy"),
        np.load(b / "embeddings/exposure_extension/GSE99577_sample_embeddings.npy"),
    ]).astype(np.float64)
    assert len(meta) == len(z) == 255 and z.shape[1] == 512 and np.isfinite(z).all()
    return meta, z


def groups(meta):
    hs=[]; ms=[]
    for study, idx in meta.query("species == 'human'").groupby("study").groups.items():
        ix=np.asarray(list(idx)); case=meta.loc[ix,"condition"].eq("case").to_numpy()
        if case.sum()>=2 and (~case).sum()>=2: hs.append((study,ix,case))
    for (study,model,phase), idx in meta.query("species == 'mouse'").groupby(["study","model","phase"]).groups.items():
        ix=np.asarray(list(idx)); case=meta.loc[ix,"condition"].eq("case").to_numpy()
        if case.sum()>=2 and (~case).sum()>=2: ms.append((f"{study}|{model}|{phase}",ix,case,study,model,phase))
    return hs,ms


def fit_transforms(z, meta):
    mu=z.mean(0); c=z-mu
    u,s,vt=np.linalg.svd(c,full_matrices=False); eig=s*s/(len(z)-1)
    tol=eig[0]*max(z.shape)*np.finfo(float).eps; rank=int((eig>tol).sum())
    cumulative=np.cumsum(eig)/eig.sum()
    ks={16,32,64,int(np.searchsorted(cumulative,.90)+1),int(np.searchsorted(cumulative,.95)+1)}
    ks=sorted(k for k in ks if k<=rank)
    eps=eig[0]*1e-8
    lw=LedoitWolf().fit(z); vals,vecs=np.linalg.eigh(lw.covariance_); vals=np.maximum(vals, np.finfo(float).eps)
    species_means={sp:z[meta.species.eq(sp)].mean(0) for sp in meta.species.unique()}
    def l2(a): return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    out={"original":z, "shared_centered":c, "l2":l2(z), "shared_centered_l2":l2(c)}
    for k in ks: out[f"pca_whiten_k{k}"]=c@vt[:k].T/np.sqrt(eig[:k]+eps)
    out["shrinkage_whiten"]=c@vecs@np.diag(1/np.sqrt(vals))
    sc=np.vstack([z[i]-species_means[meta.species.iloc[i]] for i in range(len(z))])
    out["species_centered_sensitivity"]=sc; out["species_centered_l2_sensitivity"]=l2(sc)
    for k in [1,2,5]: out[f"remove_pc{k}"]=c-(c@vt[:k].T)@vt[:k]
    # Stronger strict-test sensitivity: estimate the transform only from the two
    # extension studies, which contain neither strict study. This remains a
    # study-shift sensitivity, not a universally trained postprocessor.
    train=meta.study.isin(['GSE186334','GSE99577']).to_numpy(); et=z[train]; emu=et.mean(0); ec=et-emu
    _,es,evt=np.linalg.svd(ec,full_matrices=False); ee=es*es/(len(et)-1); eeps=ee[0]*1e-8
    for k in [16,32,64]: out[f"externalfit_pca_whiten_k{k}"]=(z-emu)@evt[:k].T/np.sqrt(ee[:k]+eeps)
    elw=LedoitWolf().fit(et); ev,evec=np.linalg.eigh(elw.covariance_);ev=np.maximum(ev,np.finfo(float).eps)
    out['externalfit_shrinkage_whiten']=(z-emu)@evec@np.diag(1/np.sqrt(ev))
    info=dict(mu=mu,vt=vt,eig=eig,cumulative=cumulative,rank=rank,ks=ks,eps=eps,
              lw=lw,lw_vals=vals,lw_vecs=vecs)
    return out,info


def make_inventory(meta, out):
    rows=[]
    audit={"GSE256068":15141,"GSE186334":13599,"GSE319769":15165,"GSE99577":15073}
    for (sp,study),d in meta.groupby(["species","study"]):
        for key,g in d.groupby(["model","phase"],dropna=False) if sp=="mouse" else [(('','all'),d)]:
            model,phase=key; n0=int(g.condition.eq('control').sum()); n1=int(g.condition.eq('case').sum())
            exp="; ".join(f"{k}: {v}" for k,v in g.exposure_category.value_counts().items())
            rows.append(dict(species=sp,study=study,exposure_composition=exp,tissue=";".join(sorted(set(g.tissue))),
                subregion=";".join(sorted(set(g.subregion))),model=model,phase=phase,n_control=n0,n_disease=n1,
                total_samples=len(g),expression_provenance=g.source.iloc[0],bridge_genes_present=audit[study],
                bridge_vocabulary_coverage=audit[study]/15165,acquisition="surgical/resection" if sp=='human' else "experimental animal",
                valid_within_study_direction=n0>=2 and n1>=2))
    pd.DataFrame(rows).to_csv(out/"eligible_studies.csv",index=False)


def direction_table(reps,meta,hs,ms,out):
    rows=[]
    z=reps["original"]
    for name,ix,case in hs:
        d=direction(z[ix],case); row=dict(direction_id=f"human|{name}",species="human",study=name,model="",phase="all",
            exposure_composition=";".join(sorted(meta.loc[ix,'exposure_category'].unique())),n_control=int((~case).sum()),n_disease=int(case.sum()),vector_norm=np.linalg.norm(d))
        row.update({f"d{i:03d}":v for i,v in enumerate(d)}); rows.append(row)
    for key,ix,case,study,model,phase in ms:
        d=direction(z[ix],case); row=dict(direction_id=key,species="mouse",study=study,model=model,phase=phase,
            exposure_composition=";".join(sorted(meta.loc[ix,'exposure_category'].unique())),n_control=int((~case).sum()),n_disease=int(case.sum()),vector_norm=np.linalg.norm(d))
        row.update({f"d{i:03d}":v for i,v in enumerate(d)}); rows.append(row)
    pd.DataFrame(rows).to_csv(out/"study_level_directions.csv",index=False)


def meta_direction(x,hs,weights=None):
    ds=[unit(direction(x[ix],case)) for _,ix,case in hs]
    if weights is None: weights=np.ones(len(ds))/len(ds)
    return unit(np.average(np.stack(ds),axis=0,weights=weights))


def perm_dirs(x, ix, case, n, rng):
    ans=np.empty((n,x.shape[1]))
    for r in range(n): ans[r]=direction(x[ix],rng.permutation(case))
    return ans


def boot_dirs(x,ix,case,n,rng):
    a=np.flatnonzero(case); b=np.flatnonzero(~case); ans=np.empty((n,x.shape[1]))
    for r in range(n): ans[r]=x[ix[rng.choice(a,len(a),True)]].mean(0)-x[ix[rng.choice(b,len(b),True)]].mean(0)
    return ans


def compare_rep(name,x,hs,ms,nperm,nboot,rng,meta_mode=True):
    if meta_mode:
        hd=meta_direction(x,hs); hparts=[perm_dirs(x,ix,c,nperm,rng) for _,ix,c in hs]
        hp=np.stack([unit(sum(unit(hparts[j][r]) for j in range(len(hs)))/len(hs)) for r in range(nperm)])
        hbparts=[boot_dirs(x,ix,c,nboot,rng) for _,ix,c in hs]
        hb=np.stack([unit(sum(unit(hbparts[j][r]) for j in range(len(hs)))/len(hs)) for r in range(nboot)])
    else:
        _,ix,c=hs[0]; hd=direction(x[ix],c); hp=perm_dirs(x,ix,c,nperm,rng); hb=boot_dirs(x,ix,c,nboot,rng)
    rows=[]; nulls=[]
    for key,ix,c,study,model,phase in ms:
        md=direction(x[ix],c); obs=cosine(hd,md); mp=perm_dirs(x,ix,c,nperm,rng); mb=boot_dirs(x,ix,c,nboot,rng)
        nv=np.sum(hp*mp,axis=1)/(np.linalg.norm(hp,axis=1)*np.linalg.norm(mp,axis=1)+1e-12)
        bv=np.sum(hb*mb,axis=1)/(np.linalg.norm(hb,axis=1)*np.linalg.norm(mb,axis=1)+1e-12)
        p=(1+np.sum(nv>=obs))/(nperm+1); lo,hi=np.quantile(bv,[.025,.975]); sd=nv.std(ddof=1)
        rows.append(dict(representation=name,mouse_direction=key,mouse_study=study,mouse_model=model,mouse_phase=phase,
            cosine=obs,angle_degrees=np.degrees(np.arccos(np.clip(obs,-1,1))),human_vector_norm=np.linalg.norm(hd),mouse_vector_norm=np.linalg.norm(md),
            bootstrap_ci_low=lo,bootstrap_ci_high=hi,null_mean=nv.mean(),null_sd=sd,standardized_vs_null=(obs-nv.mean())/sd,
            permutation_p_one_sided=p,n_permutations=nperm,n_bootstrap=nboot))
        nulls.extend(dict(representation=name,mouse_direction=key,permutation=i,cosine=v) for i,v in enumerate(nv))
    return rows,nulls


def covariance_outputs(z,meta,info,hs,ms,out):
    eig=info['eig']; p=eig/eig.sum(); pr=1/np.sum(p*p); er=np.exp(-np.sum(p[p>0]*np.log(p[p>0])))
    pd.DataFrame([dict(n_samples=len(z),embedding_dim=z.shape[1],numerical_rank=info['rank'],effective_rank_entropy=er,
        participation_ratio=pr,top_pc_variance=p[0],top_5_variance=p[:5].sum(),pca90_components=np.searchsorted(np.cumsum(p),.9)+1,
        pca95_components=np.searchsorted(np.cumsum(p),.95)+1,ledoit_wolf_shrinkage=info['lw'].shrinkage_,
        shrinkage_min_eigenvalue=info['lw_vals'].min(),shrinkage_condition_number=info['lw_vals'].max()/info['lw_vals'].min())]).to_csv(out/'latent_covariance_summary.csv',index=False)
    scores=(z-z.mean(0))@info['vt'].T
    erows=[]
    for i,v in enumerate(eig):
        erows.append(dict(pc=i+1,eigenvalue=v,variance_fraction=p[i],cumulative_variance=np.cumsum(p)[i],
            species_eta_squared=eta2(scores[:,i],meta.species),study_eta_squared=eta2(scores[:,i],meta.study),phenotype_eta_squared=eta2(scores[:,i],meta.condition)))
    pd.DataFrame(erows).to_csv(out/'latent_eigenvalues.csv',index=False)
    dirs=[('Human GSE256068',direction(z[hs[0][1]],hs[0][2]))]
    for q in ms:
        if q[3]=='GSE319769': dirs.append((f"Mouse {q[5]}",direction(z[q[1]],q[2])))
    rows=[]
    for label,d in dirs:
        e=(info['vt']@d)**2; total=np.dot(d,d)
        for cat,val in [('PC1',e[:1].sum()),('PC1-2',e[:2].sum()),('PC1-5',e[:5].sum()),('PC1-10',e[:10].sum()),('remaining',total-e[:10].sum())]:
            rows.append(dict(direction=label,component_set=cat,energy=val,energy_fraction=val/total))
    pd.DataFrame(rows).to_csv(out/'disease_vector_pc_energy.csv',index=False)


def plot_all(out,fig,meta,strict,full):
    sns.set_theme(style='whitegrid',context='talk'); fig.mkdir(parents=True,exist_ok=True)
    inv=pd.read_csv(out/'eligible_studies.csv')
    plt.figure(figsize=(10,5)); q=inv.groupby(['species','study'])[['n_control','n_disease']].sum().reset_index().melt(['species','study']); sns.barplot(q,x='study',y='value',hue='variable'); plt.ylabel('Samples'); plt.tight_layout(); plt.savefig(fig/'full_cohort_design.png',dpi=220); plt.savefig(fig/'full_cohort_design.pdf'); plt.close()
    ev=pd.read_csv(out/'latent_eigenvalues.csv'); plt.figure(figsize=(8,5)); plt.semilogy(ev.pc,ev.variance_fraction); plt.xlabel('Latent PC');plt.ylabel('Variance fraction');plt.tight_layout();plt.savefig(fig/'latent_eigenvalue_spectrum.png',dpi=220);plt.savefig(fig/'latent_eigenvalue_spectrum.pdf');plt.close()
    en=pd.read_csv(out/'disease_vector_pc_energy.csv'); plt.figure(figsize=(10,5)); sns.barplot(en[en.component_set!='remaining'],x='component_set',y='energy_fraction',hue='direction');plt.tight_layout();plt.savefig(fig/'disease_vector_pc_energy.png',dpi=220);plt.savefig(fig/'disease_vector_pc_energy.pdf');plt.close()
    for data,name,title in [(strict,'strict_unseen_postprocessing','Strict unseen'),(full,'full_cohort_postprocessing','Full study-aware')]:
        d=data[~data.representation.str.startswith('remove_')]
        plt.figure(figsize=(14,6));sns.pointplot(d,x='representation',y='cosine',hue='mouse_phase',dodge=.35);plt.xticks(rotation=55,ha='right');plt.title(title);plt.tight_layout();plt.savefig(fig/f'{name}.png',dpi=220);plt.savefig(fig/f'{name}.pdf');plt.close()
    pc=strict[strict.representation.str.startswith('remove_')];plt.figure(figsize=(9,5));sns.barplot(pc,x='representation',y='cosine',hue='mouse_phase');plt.tight_layout();plt.savefig(fig/'pc_removal_diagnostic.png',dpi=220);plt.savefig(fig/'pc_removal_diagnostic.pdf');plt.close()
    base=pd.concat([strict.assign(analysis='Strict unseen'),full[full.mouse_study.eq('GSE319769')].assign(analysis='Full/meta')]); base=base[base.representation.isin(['original','shrinkage_whiten'])]
    plt.figure(figsize=(10,5));sns.catplot(data=base,x='mouse_phase',y='cosine',hue='representation',col='analysis',kind='bar');plt.savefig(fig/'strict_vs_full_summary.png',dpi=220);plt.close('all')
    # Original human-study x mouse-direction matrix.
    sd=pd.read_csv(out/'study_level_directions.csv'); cols=[c for c in sd if c.startswith('d') and c[1:].isdigit()]
    h=sd[sd.species.eq('human')];m=sd[sd.species.eq('mouse')]; mat=np.array([[cosine(a[cols].to_numpy(float),b[cols].to_numpy(float)) for _,b in m.iterrows()] for _,a in h.iterrows()])
    plt.figure(figsize=(15,4));sns.heatmap(mat,annot=True,fmt='.2f',center=0,cmap='vlag',xticklabels=[f"{r.study}:{r.model}:{r.phase}" for _,r in m.iterrows()],yticklabels=h.study);plt.tight_layout();plt.savefig(fig/'human_study_mouse_model_heatmap.png',dpi=220);plt.savefig(fig/'human_study_mouse_model_heatmap.pdf');plt.close()
    f0=full[full.representation.eq('original')];plt.figure(figsize=(12,5));sns.barplot(f0,x='mouse_direction',y='cosine',hue='mouse_study');plt.xticks(rotation=60,ha='right');plt.tight_layout();plt.savefig(fig/'meta_human_mouse_correspondence.png',dpi=220);plt.savefig(fig/'meta_human_mouse_correspondence.pdf');plt.close()
    # Observed versus own null summary.
    q=strict[strict.representation.isin(['original','pca_whiten_k16','shrinkage_whiten'])];plt.figure(figsize=(10,5));sns.scatterplot(q,x='null_mean',y='cosine',hue='representation',style='mouse_phase',s=130);plt.axline((0,0),slope=1,color='grey',ls='--');plt.tight_layout();plt.savefig(fig/'observed_vs_null.png',dpi=220);plt.savefig(fig/'observed_vs_null.pdf');plt.close()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--benchmark-root',type=Path,required=True);ap.add_argument('--strict-permutations',type=int,default=10000);ap.add_argument('--full-permutations',type=int,default=5000);ap.add_argument('--bootstrap',type=int,default=2000);a=ap.parse_args()
    b=a.benchmark_root; out=b/'results/full_cohort_whitening';fig=b/'figures/full_cohort_whitening';out.mkdir(parents=True,exist_ok=True)
    meta,z=load_data(b);hs,ms=groups(meta);assert len(hs)==2 and len(ms)==9
    make_inventory(meta,out); reps,info=fit_transforms(z,meta);direction_table(reps,meta,hs,ms,out);covariance_outputs(z,meta,info,hs,ms,out)
    # Predeclared weights, independent of cross-species results.
    ess=np.array([c.sum()*(~c).sum()/len(c) for _,_,c in hs]);
    wr=[]
    for i,(s,ix,c) in enumerate(hs):wr += [dict(estimator='equal-study unit-direction (primary)',study=s,weight=.5),dict(estimator='effective-sample-size unit-direction (sensitivity)',study=s,weight=ess[i]/ess.sum())]
    pd.DataFrame(wr).to_csv(out/'human_meta_direction_weights.csv',index=False)
    # Original correspondence and leave-one-study-out sensitivity.
    orig=[]
    for hname,hix,hc in hs:
        hd=direction(z[hix],hc)
        for key,mix,mc,study,model,phase in ms:orig.append(dict(human_study=hname,mouse_direction=key,mouse_study=study,mouse_model=model,mouse_phase=phase,cosine=cosine(hd,direction(z[mix],mc))))
    pd.DataFrame(orig).to_csv(out/'full_cohort_correspondence.csv',index=False)
    estimator_rows=[]
    for ename,w in [('equal-study unit-direction (primary)',np.ones(len(hs))/len(hs)),('effective-sample-size unit-direction (sensitivity)',ess/ess.sum())]:
        hd=meta_direction(z,hs,w)
        for key,mix,mc,study,model,phase in ms:
            estimator_rows.append(dict(estimator=ename,mouse_direction=key,mouse_study=study,mouse_model=model,mouse_phase=phase,cosine=cosine(hd,direction(z[mix],mc))))
    pd.DataFrame(estimator_rows).to_csv(out/'human_meta_estimator_comparison.csv',index=False)
    loo=[]
    for omitted,_,_ in hs:
        kept=[h for h in hs if h[0]!=omitted]; hd=meta_direction(z,kept)
        for key,mix,mc,study,model,phase in ms:loo.append(dict(omitted_human_study=omitted,remaining_human_studies=';'.join(x[0] for x in kept),mouse_direction=key,mouse_phase=phase,cosine=cosine(hd,direction(z[mix],mc))))
    pd.DataFrame(loo).to_csv(out/'human_meta_leave_one_study_out.csv',index=False)
    rng=np.random.default_rng(SEED); strict_rows=[];strict_null=[];full_rows=[];full_null=[]
    strict_h=[x for x in hs if x[0]=='GSE256068'];strict_m=[x for x in ms if x[3]=='GSE319769']
    for name,x in reps.items():
        r,n=compare_rep(name,x,strict_h,strict_m,a.strict_permutations,a.bootstrap,rng,False);strict_rows+=r;strict_null+=n
        if not name.startswith('externalfit_'):
            r,n=compare_rep(name,x,hs,ms,a.full_permutations,a.bootstrap,rng,True);full_rows+=r;full_null+=n
    strict=pd.DataFrame(strict_rows);full=pd.DataFrame(full_rows)
    # Exact original primary row values are authoritative and preserved.
    frozen=pd.read_csv(b/'results/cross_species_direction_metrics.csv').query("method == 'Bridge'")
    for row in frozen.itertuples():
        ix=(strict.representation=='original')&(strict.mouse_phase==row.mouse_phase)
        for c in ['observed_cosine','angle_degrees','human_vector_norm','mouse_vector_norm','bootstrap_ci_low','bootstrap_ci_high','null_mean','null_sd','standardized_vs_null','permutation_p_one_sided']:
            target='cosine' if c=='observed_cosine' else c; strict.loc[ix,target]=getattr(row,c)
    strict.to_csv(out/'strict_whitening_results.csv',index=False);full.to_csv(out/'full_cohort_whitening_results.csv',index=False)
    sn=pd.DataFrame(strict_null);fn=pd.DataFrame(full_null)
    sn.to_csv(out/'strict_whitening_permutations.csv.gz',index=False,compression='gzip');fn.to_csv(out/'full_cohort_whitening_permutations.csv.gz',index=False,compression='gzip')
    for frame,name in [(sn,'strict_whitening_permutations.csv'),(fn,'full_cohort_whitening_permutations.csv')]:
        frame.groupby(['representation','mouse_direction']).cosine.agg(n_permutations='size',null_mean='mean',null_sd='std',null_q025=lambda x:x.quantile(.025),null_median='median',null_q975=lambda x:x.quantile(.975)).reset_index().to_csv(out/name,index=False)
    pc=strict[strict.representation.str.startswith('remove_')].copy();pc.to_csv(out/'pc_removal_results.csv',index=False)
    tests=pd.concat([strict.assign(analysis='strict'),full.assign(analysis='full')],ignore_index=True);tests['is_prespecified_primary']=tests.representation.eq('original')
    tests['bh_fdr_all_postprocessing']=multipletests(tests.permutation_p_one_sided,method='fdr_bh')[1]
    for analysis in tests.analysis.unique():
        ix=tests.analysis.eq(analysis)&~tests.is_prespecified_primary;tests.loc[ix,'bh_fdr_within_analysis_diagnostics']=multipletests(tests.loc[ix,'permutation_p_one_sided'],method='fdr_bh')[1]
    tests.to_csv(out/'postprocessing_multiple_testing.csv',index=False)
    plot_all(out,fig,meta,strict,full)
    prov=dict(seed=SEED,samples=len(meta),human_studies=[x[0] for x in hs],mouse_directions=[x[0] for x in ms],primary_meta_estimator='equal study weight after unit-normalizing each within-study direction',
        transforms=list(reps),pca_whitening_k=info['ks'],transformation_fit='single shared phenotype-blind transform fitted on all 255 eligible embeddings; descriptive/transductive, not independent test fitting',
        null='labels independently permuted within each human study and each mouse model/phase; transform frozen because it is label-free',strict_permutations=a.strict_permutations,full_permutations=a.full_permutations,bootstrap=a.bootstrap,
        limitations=['only two eligible human studies','study/exposure/biology remain confounded','pooled transform uses evaluation embeddings without labels','mouse GSE99577 models share one originating study'])
    (out/'analysis_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    print(strict[['representation','mouse_phase','cosine','permutation_p_one_sided']].to_string(index=False));print('\nFULL ORIGINAL\n',full.query("representation=='original'")[['mouse_direction','cosine','permutation_p_one_sided']].to_string(index=False))

if __name__=='__main__': main()
