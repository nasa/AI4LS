#!/usr/bin/env python3
"""Temporal concordance diagnostics from saved Hallmark IG pathway results only."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse, json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PHASES=["Acute","Intermediate","Chronic"]
SEED=20260924

def metrics(x,y):
    nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y));diff=x-y
    return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
        cosine=float(np.dot(x,y)/max(nx*ny,1e-12)),sign_concordance=float(np.mean(np.sign(x)==np.sign(y))),
        y_equals_x_rmse=float(np.sqrt(np.mean(diff**2)/2)),euclidean_distance=float(np.linalg.norm(diff)),
        normalized_distance=float(np.linalg.norm(diff)/max(nx+ny,1e-12)),human_norm=nx,mouse_norm=ny,
        human_mean_abs=float(np.mean(np.abs(x))),mouse_mean_abs=float(np.mean(np.abs(y))))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=10000);ap.add_argument("--permutations",type=int,default=10000);ap.add_argument("--seed",type=int,default=SEED);a=ap.parse_args()
    b=a.benchmark_root;out=b/"results/hallmark_head";figdir=b/"figures/hallmark_head";figdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(b/"results/exposure_extension/ig_pathway_conservation.csv").query("library=='Hallmark'")
    vectors={};terms=None
    for phase in PHASES:
        h=d[(d.mouse_phase==phase)&(d.analysis=='human_ig')].set_index('term').sort_index()
        m=d[(d.mouse_phase==phase)&(d.analysis=='mouse_ig')].set_index('term').sort_index()
        assert len(h)==len(m)==50 and h.index.equals(m.index)
        if terms is None:terms=h.index.to_numpy()
        assert np.allclose(h.rank_z.to_numpy(),vectors.get('human',h.rank_z.to_numpy()))
        vectors['human']=h.rank_z.to_numpy(float);vectors[phase]=m.rank_z.to_numpy(float)
    rng=np.random.default_rng(a.seed);metric_names=list(metrics(vectors['human'],vectors['Acute']))
    observed=[];boot={p:{k:np.empty(a.bootstrap) for k in metric_names} for p in PHASES}
    perm={p:{k:np.empty(a.permutations) for k in ['pearson','spearman','cosine','sign_concordance','normalized_distance']} for p in PHASES}
    for phase in PHASES:
        obs=metrics(vectors['human'],vectors[phase]);observed.append(dict(phase=phase,pathways=50,**obs))
    # Paired panel bootstrap: a pathway and all phase measurements travel together.
    for rep in range(a.bootstrap):
        ix=rng.integers(0,50,50)
        for phase in PHASES:
            z=metrics(vectors['human'][ix],vectors[phase][ix])
            for k in metric_names:boot[phase][k][rep]=z[k]
    # Pathway-identity null; preserves each vector's values and breaks named matching.
    for rep in range(a.permutations):
        for phase in PHASES:
            z=metrics(vectors['human'],rng.permutation(vectors[phase]))
            for k in perm[phase]:perm[phase][k][rep]=z[k]
    obsdf=pd.DataFrame(observed)
    rows=[]
    for row in obsdf.itertuples():
        for k in metric_names:
            lo,hi=np.quantile(boot[row.phase][k],[.025,.975])
            p=np.nan
            if k in perm[row.phase]:
                val=getattr(row,k);null=perm[row.phase][k]
                p=(1+np.sum(null>=val))/(a.permutations+1) if k!='normalized_distance' else (1+np.sum(null<=val))/(a.permutations+1)
            rows.append(dict(phase=row.phase,metric=k,observed=getattr(row,k),bootstrap_ci_low=lo,bootstrap_ci_high=hi,pathway_identity_permutation_p=p))
    long=pd.DataFrame(rows);long.to_csv(out/"ig_temporal_concordance_metrics.csv",index=False)
    pd.DataFrame({"pathway":terms,"human_rank_z":vectors['human'],**{f"mouse_{p.lower()}_rank_z":vectors[p] for p in PHASES}}).to_csv(out/"ig_temporal_hallmark_vectors.csv",index=False)
    # Prespecified temporal comparisons. Higher is more concordant except distance.
    temporal=[]
    for k in ['pearson','spearman','cosine','sign_concordance','normalized_distance','y_equals_x_rmse','mouse_norm','mouse_mean_abs']:
        vals=dict(zip(obsdf.phase,obsdf[k]));delta=vals['Chronic']-vals['Acute'];bd=boot['Chronic'][k]-boot['Acute'][k]
        increasing=k not in ['normalized_distance','y_equals_x_rmse','mouse_norm','mouse_mean_abs']
        one_sided=(1+np.sum(bd<=0))/(a.bootstrap+1) if increasing else (1+np.sum(bd>=0))/(a.bootstrap+1)
        monotonic=np.mean((boot['Acute'][k]<boot['Intermediate'][k])&(boot['Intermediate'][k]<boot['Chronic'][k])) if increasing else np.mean((boot['Acute'][k]>boot['Intermediate'][k])&(boot['Intermediate'][k]>boot['Chronic'][k]))
        temporal.append(dict(metric=k,acute=vals['Acute'],intermediate=vals['Intermediate'],chronic=vals['Chronic'],chronic_minus_acute=delta,
            delta_ci_low=np.quantile(bd,.025),delta_ci_high=np.quantile(bd,.975),bootstrap_one_sided_p=one_sided,bootstrap_monotonic_fraction=monotonic,
            concordance_improvement_direction="increase" if increasing else "decrease"))
    pd.DataFrame(temporal).to_csv(out/"ig_temporal_concordance_tests.csv",index=False)
    # Compact, publication-ready summary; values are point estimates with bootstrap CIs.
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    panels=[('pearson','Pearson r'),('spearman','Spearman ρ'),('cosine','Cosine similarity'),('sign_concordance','Same-sign pathways'),('normalized_distance','Normalized distance'),('mouse_norm','Mouse vector norm')]
    fig,axs=plt.subplots(2,3,figsize=(12.8,7.4),constrained_layout=True)
    x=np.arange(3)
    for ax,(k,title) in zip(axs.ravel(),panels):
        q=long[long.metric==k].set_index('phase').loc[PHASES]
        y=q.observed.to_numpy();lo=q.bootstrap_ci_low.to_numpy();hi=q.bootstrap_ci_high.to_numpy()
        ax.errorbar(x,y,yerr=[y-lo,hi-y],color='#3f6f8f',marker='o',ms=6,lw=1.8,capsize=3)
        ax.set_xticks(x,PHASES);ax.set_title(title,fontweight='bold');ax.grid(axis='y',color='#e5e5e5',lw=.6)
        if k in ['pearson','spearman','cosine']:ax.axhline(0,color='#777777',lw=.7)
        if k=='sign_concordance':ax.set_ylim(0,1);ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    fig.suptitle('Bridge IG Hallmark concordance across epilepsy phases',fontsize=15,fontweight='bold')
    base=figdir/'ig_temporal_concordance_summary'
    for ext in ['png','pdf','svg']:fig.savefig(base.with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)
    (out/'ig_temporal_concordance_provenance.json').write_text(json.dumps({"input":"results/exposure_extension/ig_pathway_conservation.csv",
        "effect":"saved Hallmark rank_z for human_ig and mouse_ig","pathways":50,"phases":PHASES,"seed":a.seed,"bootstrap":a.bootstrap,
        "bootstrap_unit":"paired Hallmark pathway across human and all mouse phases","permutation":a.permutations,
        "permutation_null":"shuffle mouse pathway identities within phase","distance":"norm(human-mouse)/(norm(human)+norm(mouse)); raw orthogonal RMSE also saved",
        "limitation":"Hallmark sets overlap, so pathway bootstrap/permutation intervals are descriptive panel-resampling sensitivities rather than biological-sample uncertainty; upstream IG/enrichment was not rerun"},indent=2)+'\n')
    print(obsdf.to_string(index=False));print('\nTemporal tests\n',pd.DataFrame(temporal).to_string(index=False))
if __name__=='__main__':main()
