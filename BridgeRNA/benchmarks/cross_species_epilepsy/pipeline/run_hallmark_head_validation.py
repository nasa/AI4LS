#!/usr/bin/env python3
"""Apply the separately frozen GTEx Hallmark probe to frozen MTLE embeddings.

The probe and its source worktree are read-only.  This analysis does not run or
modify Bridge: it applies the exact affine probe to already frozen, unnormalised
512-dimensional sample embeddings, then performs label permutations and grouped
biological-sample bootstraps.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

SEED = 20260924
PHASES = ["Acute", "Intermediate", "Chronic"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def direction(x, case):
    return x[case].mean(0) - x[~case].mean(0)


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def metrics(a, b):
    return dict(pearson=float(pearsonr(a, b).statistic),
                spearman=float(spearmanr(a, b).statistic), cosine=cosine(a, b))


def bh(x):
    return multipletests(np.asarray(x), method="fdr_bh")[1]


def probe_scores(z, probe):
    return ((z - probe["mean"]) / probe["scale"]) @ probe["weight"].T + probe["bias"]


def load_strict(b: Path, probe):
    meta = pd.read_csv(b / "results/final_primary_manifest.csv")
    hm = meta.query("species == 'human'").sort_values("benchmark_sample_id").reset_index(drop=True)
    mm = meta.query("species == 'mouse'").sort_values("benchmark_sample_id").reset_index(drop=True)
    he = np.load(b / "embeddings/human_sample_embeddings.npy").astype(float)
    me = np.load(b / "embeddings/mouse_sample_embeddings.npy").astype(float)
    assert he.shape == (68, 512) and me.shape == (36, 512)
    hs, ms = probe_scores(he, probe), probe_scores(me, probe)
    hc = hm.phenotype.str.contains("epilepsy", case=False).to_numpy()
    mouse = {}
    for phase in PHASES:
        take = mm.phase.eq(phase).to_numpy()
        mc = mm.loc[take, "phenotype"].eq("Case").to_numpy()
        assert mc.sum() == 6 and (~mc).sum() == 6
        mouse[phase] = (ms[take], mc)
    assert hc.sum() == 58 and (~hc).sum() == 10 and np.isfinite(hs).all() and np.isfinite(ms).all()
    return hm, mm, hs, hc, mouse


def strict_analysis(hs, hc, mouse, hallmarks, nperm, nboot, rng):
    hd = direction(hs, hc)
    result, nulls, per_term = [], [], []
    hi1, hi0 = np.flatnonzero(hc), np.flatnonzero(~hc)
    for phase in PHASES:
        ms, mc = mouse[phase]; md = direction(ms, mc); obs = metrics(hd, md)
        null = {k: np.empty(nperm) for k in obs}
        null_product = np.empty((nperm, len(hallmarks)))
        for r in range(nperm):
            ph, pm = rng.permutation(hc), rng.permutation(mc)
            dh, dm = direction(hs, ph), direction(ms, pm)
            for k, v in metrics(dh, dm).items(): null[k][r] = v
            null_product[r] = dh * dm
        mi1, mi0 = np.flatnonzero(mc), np.flatnonzero(~mc)
        boot_h, boot_m, boot_product = [], [], []
        boot_global = {k: [] for k in obs}
        for _ in range(nboot):
            dh = hs[rng.choice(hi1, len(hi1))].mean(0) - hs[rng.choice(hi0, len(hi0))].mean(0)
            dm = ms[rng.choice(mi1, len(mi1))].mean(0) - ms[rng.choice(mi0, len(mi0))].mean(0)
            boot_h.append(dh); boot_m.append(dm); boot_product.append(dh * dm)
            for k, v in metrics(dh, dm).items(): boot_global[k].append(v)
        boot_h, boot_m, boot_product = map(np.asarray, (boot_h, boot_m, boot_product))
        for statistic, value in obs.items():
            p = (1 + np.sum(null[statistic] >= value)) / (nperm + 1)
            lo, hi = np.quantile(boot_global[statistic], [.025, .975])
            result.append(dict(phase=phase, statistic=statistic, observed=value,
                               bootstrap_ci_low=lo, bootstrap_ci_high=hi,
                               null_mean=null[statistic].mean(), null_sd=null[statistic].std(ddof=1),
                               standardized_vs_null=(value-null[statistic].mean())/null[statistic].std(ddof=1),
                               permutation_p_one_sided=p))
            nulls.extend(dict(phase=phase, statistic=statistic, permutation=i, value=v)
                         for i, v in enumerate(null[statistic]))
        product = hd * md
        pc = (1 + (null_product >= product).sum(0)) / (nperm + 1)
        pdv = (1 + (null_product <= product).sum(0)) / (nperm + 1)
        qc, qd = bh(pc), bh(pdv)
        for j, term in enumerate(hallmarks):
            category = "conserved" if product[j] > 0 and qc[j] < .05 else (
                       "discordant" if product[j] < 0 and qd[j] < .05 else "unresolved")
            per_term.append(dict(phase=phase, hallmark=term, human_delta=hd[j], mouse_delta=md[j],
                product=product[j], human_delta_ci_low=np.quantile(boot_h[:,j],.025),
                human_delta_ci_high=np.quantile(boot_h[:,j],.975),
                mouse_delta_ci_low=np.quantile(boot_m[:,j],.025), mouse_delta_ci_high=np.quantile(boot_m[:,j],.975),
                product_ci_low=np.quantile(boot_product[:,j],.025), product_ci_high=np.quantile(boot_product[:,j],.975),
                conserved_p=pc[j], conserved_q=qc[j], discordant_p=pdv[j], discordant_q=qd[j],
                classification=category, direction_consistent=np.sign(hd[j]) == np.sign(md[j])))
    return pd.DataFrame(result), pd.DataFrame(nulls), pd.DataFrame(per_term)


def full_sensitivity(b, probe, hallmarks):
    """Equal-study-weighted unit human meta-direction; descriptive secondary analysis."""
    primary = pd.read_csv(b / "results/final_primary_manifest.csv")
    hm = primary.query("species=='human'").sort_values("benchmark_sample_id")
    mm = primary.query("species=='mouse'").sort_values("benchmark_sample_id")
    groups_h, groups_m = [], []
    he = probe_scores(np.load(b/"embeddings/human_sample_embeddings.npy"), probe)
    hc = hm.phenotype.str.contains("epilepsy", case=False).to_numpy(); groups_h.append(("GSE256068",he,hc))
    h2m = pd.read_csv(b/"results/exposure_extension/GSE186334_input_manifest.csv")
    h2 = probe_scores(np.load(b/"embeddings/exposure_extension/GSE186334_sample_embeddings.npy"), probe)
    groups_h.append(("GSE186334",h2,h2m.condition.eq("MTLE").to_numpy()))
    me = probe_scores(np.load(b/"embeddings/mouse_sample_embeddings.npy"), probe)
    for phase in PHASES:
        take=mm.phase.eq(phase).to_numpy(); groups_m.append(("GSE319769",mm.loc[take,"model"].iloc[0],phase,me[take],mm.loc[take,"phenotype"].eq("Case").to_numpy()))
    m2m=pd.read_csv(b/"results/exposure_extension/GSE99577_input_manifest.csv")
    m2=probe_scores(np.load(b/"embeddings/exposure_extension/GSE99577_sample_embeddings.npy"),probe)
    for (model,phase),idx in m2m.groupby(["model","phase"]).groups.items():
        ix=m2m.index.get_indexer(idx); groups_m.append(("GSE99577",model,phase,m2[ix],m2m.loc[idx,"condition"].eq("case").to_numpy()))
    hdirs=[]
    for study,x,c in groups_h:
        d=direction(x,c); hdirs.append(d/max(np.linalg.norm(d),1e-12))
    meta=np.mean(hdirs,axis=0); meta/=max(np.linalg.norm(meta),1e-12)
    rows=[]
    for study,model,phase,x,c in groups_m:
        d=direction(x,c)
        rows.append(dict(human_estimator="equal-study mean of unit within-study Hallmark directions",
                         human_studies="GSE256068;GSE186334",mouse_study=study,mouse_model=model,
                         mouse_phase=phase,n_control=int((~c).sum()),n_disease=int(c.sum()),**metrics(meta,d)))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--benchmark-root",type=Path,required=True)
    ap.add_argument("--hallmark-root",type=Path,required=True); ap.add_argument("--permutations",type=int,default=10000)
    ap.add_argument("--bootstrap",type=int,default=5000); ap.add_argument("--seed",type=int,default=SEED)
    a=ap.parse_args(); b=a.benchmark_root; out=b/"results/hallmark_head"; out.mkdir(parents=True,exist_ok=True)
    probe_path=a.hallmark_root/"results/frozen_gtex_hallmark_probe.npz"
    order_path=a.hallmark_root/"results/frozen_hallmark_order.csv"
    probe=np.load(probe_path,allow_pickle=True); hallmarks=probe["hallmarks"].astype(str)
    order=pd.read_csv(order_path); assert order.shape[0]==50 and np.array_equal(order.iloc[:,-1].astype(str),hallmarks)
    hm,mm,hs,hc,mouse=load_strict(b,probe)
    rng=np.random.default_rng(a.seed)
    global_res,nulls,terms=strict_analysis(hs,hc,mouse,hallmarks,a.permutations,a.bootstrap,rng)
    global_res["family_q"] = bh(global_res.permutation_p_one_sided)
    global_res.to_csv(out/"strict_hallmark_correspondence.csv",index=False)
    nulls.to_csv(out/"strict_hallmark_permutations.csv.gz",index=False,compression="gzip")
    terms.to_csv(out/"strict_individual_hallmarks.csv",index=False)
    score_rows=[]
    for i,row in hm.iterrows(): score_rows.extend(dict(species="human",sample_id=row.benchmark_sample_id,phase="all",phenotype="case" if hc[i] else "control",hallmark=h,value=hs[i,j]) for j,h in enumerate(hallmarks))
    for phase,(x,c) in mouse.items():
        for i in range(len(x)): score_rows.extend(dict(species="mouse",sample_id=f"{phase}:{i}",phase=phase,phenotype="case" if c[i] else "control",hallmark=h,value=x[i,j]) for j,h in enumerate(hallmarks))
    pd.DataFrame(score_rows).to_parquet(out/"strict_sample_hallmark_scores.parquet",index=False)
    full_sensitivity(b,probe,hallmarks).to_csv(out/"full_cohort_sensitivity.csv",index=False)
    prov={"analysis":"frozen 50-Hallmark head on MTLE frozen sample embeddings","seed":a.seed,
          "permutations":a.permutations,"bootstrap":a.bootstrap,"probe":str(probe_path),
          "probe_sha256":sha256(probe_path),"hallmark_order":str(order_path),"hallmark_order_sha256":sha256(order_path),
          "probe_formula":"((z - GTEx_mean) / GTEx_scale) @ weight.T + bias","embedding_normalization":False,
          "bridge_checkpoint":"external_assets/model/r7hnr92k/best_model.pt",
          "bridge_checkpoint_sha256":"f3491beaa697a0408dc1daeb6f8d648566bd46bafc6e44938d723e7ffc325541",
          "input_preprocessing":"natural log1p(TPM), canonical 15165-gene order",
          "inference_note":"cached frozen MTLE 512-D embeddings reused; affine head application is exactly equivalent to rerunning the unchanged encoder",
          "individual_null":"independent phenotype-label permutation product; BH within phase across 50 Hallmarks separately for conserved and discordant tails",
          "full_sensitivity":"descriptive only; equal-study weighted mean of unit within-study human Hallmark directions"}
    (out/"provenance.json").write_text(json.dumps(prov,indent=2)+"\n")
    print(global_res.to_string(index=False)); print("\nIndividual classifications:\n",terms.classification.value_counts())

if __name__ == "__main__": main()
