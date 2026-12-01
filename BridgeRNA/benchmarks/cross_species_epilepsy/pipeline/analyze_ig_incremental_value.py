#!/usr/bin/env python3
"""Held-out incremental-value test for saved Bridge IG and DE results.

The outcome is fixed before model fitting: both species have DESeq2 BH q < 0.05
and their log2 fold changes have opposite signs.  DE direction is deliberately
excluded from all predictors.  The conventional model uses only unsigned DE
magnitude/evidence and expression; the nested model adds saved IG features.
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
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm

SEED = 20260927
N_FOLDS = 5
N_BOOT = 2000
PHASES = ["Acute", "Intermediate", "Chronic"]
BASE = ["human_de_abs", "mouse_de_abs", "human_de_evidence", "mouse_de_evidence",
        "human_expression", "mouse_expression"]
IG = ["human_ig_abs", "mouse_ig_abs", "ig_sign_discordant"]
OUTCOMES = {
    "primary_q05": (0.05, 0.0),
    "strict_q01": (0.01, 0.0),
    "lenient_q10": (0.10, 0.0),
    "q05_abs_log2fc_05": (0.05, 0.5),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["human_de_abs"] = np.log1p(d.human_log2fc.abs())
    d["mouse_de_abs"] = np.log1p(d.mouse_log2fc.abs())
    d["human_de_evidence"] = -np.log10(d.human_padj.clip(1e-300, 1.0))
    d["mouse_de_evidence"] = -np.log10(d.mouse_padj.clip(1e-300, 1.0))
    d["human_expression"] = np.log1p(d.human_baseMean.clip(lower=0))
    d["mouse_expression"] = np.log1p(d.mouse_baseMean.clip(lower=0))
    # Multiplication by a fixed constant only improves numerical readability;
    # every continuous predictor is standardized inside each training fold.
    d["human_ig_abs"] = np.log1p(d.human_ig.abs() * 1e6)
    d["mouse_ig_abs"] = np.log1p(d.mouse_ig.abs() * 1e6)
    d["ig_sign_discordant"] = (np.sign(d.human_ig) != np.sign(d.mouse_ig)).astype(float)
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=BASE + IG).copy()
    for name, (q, effect) in OUTCOMES.items():
        d[name] = ((d.human_padj < q) & (d.mouse_padj < q) &
                   (np.sign(d.human_log2fc) != np.sign(d.mouse_log2fc)) &
                   (d.human_log2fc.abs() >= effect) & (d.mouse_log2fc.abs() >= effect)).astype(int)
    return d


def folds_for(d: pd.DataFrame, pooled: bool) -> np.ndarray:
    y = d.primary_q05.to_numpy()
    if pooled:
        splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
        iterator = splitter.split(d, y, groups=d.human_gene)
    else:
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
        iterator = splitter.split(d, y)
    fold = np.full(len(d), -1, dtype=int)
    for k, (_, test) in enumerate(iterator):
        fold[test] = k
    assert np.all(fold >= 0)
    if pooled:
        assert d.assign(fold=fold).groupby("human_gene").fold.nunique().max() == 1
    return fold


def model(features: list[str], pooled: bool) -> Pipeline:
    numeric = features
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler())]), numeric)]
    if pooled:
        transformers.append(("phase", OneHotEncoder(drop="first", handle_unknown="ignore"), ["phase"]))
    return Pipeline([
        ("features", ColumnTransformer(transformers, remainder="drop")),
        ("model", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=3000,
                                     random_state=SEED)),
    ])


def oof(d: pd.DataFrame, fold: np.ndarray, outcome: str, features: list[str], pooled: bool) -> np.ndarray:
    pred = np.full(len(d), np.nan)
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        m = model(features, pooled)
        m.fit(d.loc[tr], d.loc[tr, outcome])
        pred[te] = m.predict_proba(d.loc[te])[:, 1]
    assert np.isfinite(pred).all()
    return pred


def score(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def paired_bootstrap(d: pd.DataFrame, y: np.ndarray, pb: np.ndarray, pf: np.ndarray,
                     pooled: bool, n_boot: int = N_BOOT) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + (100 if pooled else len(d)))
    draws = []
    if pooled:
        genes = d.human_gene.unique()
        locations = {g: np.flatnonzero(d.human_gene.to_numpy() == g) for g in genes}
        sampler = lambda: np.concatenate([locations[g] for g in rng.choice(genes, len(genes), replace=True)])
    else:
        sampler = lambda: rng.integers(0, len(d), len(d))
    for b in range(n_boot):
        idx = sampler()
        if np.unique(y[idx]).size < 2:
            continue
        rb, ab = score(y[idx], pb[idx]); rf, af = score(y[idx], pf[idx])
        draws.append((b, rb, rf, rf-rb, ab, af, af-ab))
    return pd.DataFrame(draws, columns=["draw", "baseline_auroc", "full_auroc", "delta_auroc",
                                             "baseline_auprc", "full_auprc", "delta_auprc"])


def ci(x: pd.Series) -> tuple[float, float]:
    return tuple(np.quantile(x, [0.025, 0.975]).astype(float))


def nested_test(d: pd.DataFrame, outcome: str, pooled: bool) -> dict:
    cols = BASE + IG
    x = d[cols].copy()
    x[BASE + IG[:-1]] = StandardScaler().fit_transform(x[BASE + IG[:-1]])
    if pooled:
        x = pd.concat([x, pd.get_dummies(d.phase, prefix="phase", drop_first=True, dtype=float)], axis=1)
    x = sm.add_constant(x.astype(float), has_constant="add")
    xb = x.drop(columns=IG)
    y = d[outcome].astype(float)
    fit_b = sm.GLM(y, xb, family=sm.families.Binomial()).fit()
    fit_f_plain = sm.GLM(y, x, family=sm.families.Binomial()).fit()
    if pooled:
        fit_f = sm.GLM(y, x, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d.human_gene.to_numpy()})
        covariance = "gene-cluster robust"
    else:
        fit_f = sm.GLM(y, x, family=sm.families.Binomial()).fit(cov_type="HC3")
        covariance = "HC3 gene-row robust"
    lr = 2 * (fit_f_plain.llf - fit_b.llf)
    beta = float(fit_f.params["ig_sign_discordant"])
    lo, hi = fit_f.conf_int().loc["ig_sign_discordant"].astype(float)
    return {
        "lr_statistic": float(lr), "lr_df": len(IG), "lr_p": float(chi2.sf(lr, len(IG))),
        "ig_discordance_log_odds": beta, "ig_discordance_odds_ratio": float(np.exp(beta)),
        "ig_discordance_or_ci_low": float(np.exp(lo)), "ig_discordance_or_ci_high": float(np.exp(hi)),
        "ig_discordance_p": float(fit_f.pvalues["ig_sign_discordant"]), "covariance": covariance,
    }


def comparison(d: pd.DataFrame, analysis: str, outcome: str, pooled: bool, fold: np.ndarray,
               full_features: list[str] = BASE + IG, bootstrap: bool = True) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray]:
    y = d[outcome].to_numpy()
    pb = oof(d, fold, outcome, BASE, pooled)
    pf = oof(d, fold, outcome, full_features, pooled)
    rb, ab = score(y, pb); rf, af = score(y, pf)
    boot = paired_bootstrap(d, y, pb, pf, pooled) if bootstrap else pd.DataFrame()
    if bootstrap:
        rlo, rhi = ci(boot.delta_auroc); alo, ahi = ci(boot.delta_auprc)
    else:
        rlo = rhi = alo = ahi = np.nan
    row = {"analysis": analysis, "outcome": outcome, "n": len(d), "positives": int(y.sum()),
           "prevalence": float(y.mean()), "baseline_auroc": rb, "full_auroc": rf,
           "delta_auroc": rf-rb, "delta_auroc_ci_low": rlo, "delta_auroc_ci_high": rhi,
           "baseline_auprc": ab, "full_auprc": af, "delta_auprc": af-ab,
           "delta_auprc_ci_low": alo, "delta_auprc_ci_high": ahi,
           "folds": N_FOLDS, "uncertainty_unit": "genes"}
    return row, boot.assign(analysis=analysis, outcome=outcome), pb, pf


def plot(perf: pd.DataFrame, nested: pd.DataFrame, out: Path) -> None:
    q = perf.query("outcome == 'primary_q05'").set_index("analysis").loc[["Acute", "Intermediate", "Chronic", "Pooled"]]
    n = nested.set_index("analysis").loc[q.index]
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.5, "axes.spines.top":False,
                         "axes.spines.right":False, "pdf.fonttype":42, "ps.fonttype":42})
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.4), constrained_layout=True)
    colors = ["#2f6f9f", "#5d9c76", "#ba7c32", "#674c8c"]
    y = np.arange(len(q))
    for j, (metric, title) in enumerate([("auroc", "Held-out ΔAUROC"), ("auprc", "Held-out ΔAUPRC")]):
        val=q[f"delta_{metric}"].to_numpy(); lo=q[f"delta_{metric}_ci_low"].to_numpy(); hi=q[f"delta_{metric}_ci_high"].to_numpy()
        ax[j].errorbar(val,y,xerr=[val-lo,hi-val],fmt="none",ecolor=colors[0],capsize=3,lw=1.4)
        ax[j].scatter(val,y,c=colors,s=48,zorder=3,edgecolor="white",lw=.5)
        ax[j].axvline(0,color="#555",lw=.8,ls="--");ax[j].set_yticks(y,q.index if j==0 else [""]*len(q));ax[j].invert_yaxis();ax[j].set_title(title);ax[j].grid(axis="x",color="#e5e5e5",lw=.6)
    odds=n.ig_discordance_odds_ratio.to_numpy(); lo=n.ig_discordance_or_ci_low.to_numpy();hi=n.ig_discordance_or_ci_high.to_numpy()
    ax[2].errorbar(odds,y,xerr=[odds-lo,hi-odds],fmt="none",ecolor=colors[0],capsize=3,lw=1.4)
    ax[2].scatter(odds,y,c=colors,s=48,zorder=3,edgecolor="white",lw=.5);ax[2].axvline(1,color="#555",lw=.8,ls="--")
    ax[2].set_yticks(y,[""]*len(q));ax[2].invert_yaxis();ax[2].set_title("Adjusted IG-discordance odds ratio");ax[2].grid(axis="x",color="#e5e5e5",lw=.6)
    fig.suptitle("Incremental value of Bridge IG beyond unsigned conventional DE", fontsize=13.5, fontweight="bold")
    fig.text(.5,-.01,"Points are estimates; bars are paired gene-bootstrap 95% CIs (left/middle) or robust model 95% CIs (right).",ha="center",fontsize=8)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out.with_suffix("."+ext), dpi=300 if ext=="png" else None, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", type=Path, required=True)
    args = ap.parse_args(); root = args.benchmark_root.resolve()
    source = root / "results/hallmark_head/gene_de_ortholog_landscape.csv"
    out = root / "results/hallmark_head/incremental_value"; out.mkdir(parents=True, exist_ok=True)
    fig = root / "figures/hallmark_head/incremental_value"; fig.parent.mkdir(parents=True, exist_ok=True)
    d = prepare(source)
    assert not any("sign" in x or "product" in x or "agreement" in x for x in BASE)
    assert d[BASE + IG].notna().all().all() and d.human_gene.notna().all()
    pd.DataFrame([{
        "phase": phase, "complete_case_rows": len(q), "unique_human_genes": q.human_gene.nunique(),
        "primary_positive_genes": int(q.primary_q05.sum()), "primary_prevalence": float(q.primary_q05.mean()),
        "duplicate_phase_gene_rows": int(q.duplicated(["phase", "human_gene"]).sum()),
        "finite_predictors": bool(np.isfinite(q[BASE + IG].to_numpy()).all()),
    } for phase, q in d.groupby("phase", sort=False)]).to_csv(out/"qc_summary.csv", index=False)
    analyses = [(p, d[d.phase == p].reset_index(drop=True), False) for p in PHASES]
    analyses.append(("Pooled", d.reset_index(drop=True), True))
    perf, tests, predictions, folds_out, boots = [], [], [], [], []
    fold_cache = {}
    for name, q, pooled in analyses:
        fold = folds_for(q, pooled); fold_cache[name] = fold
        folds_out.append(pd.DataFrame({"analysis":name,"human_gene":q.human_gene,"phase":q.phase,"fold":fold,"outcome":q.primary_q05}))
        for outcome in OUTCOMES:
            row, b, pb, pf = comparison(q, name, outcome, pooled, fold, bootstrap=outcome=="primary_q05")
            perf.append(row); boots.append(b)
            if outcome == "primary_q05":
                tests.append({"analysis":name,"outcome":outcome,**nested_test(q,outcome,pooled)})
                predictions.append(pd.DataFrame({"analysis":name,"human_gene":q.human_gene,"mouse_gene":q.mouse_gene,
                    "phase":q.phase,"fold":fold,"outcome":q[outcome],"baseline_probability":pb,"full_probability":pf}))
    performance=pd.DataFrame(perf); nested=pd.DataFrame(tests)
    performance.to_csv(out/"model_performance.csv",index=False);nested.to_csv(out/"nested_model_tests.csv",index=False)
    pd.concat(predictions).to_csv(out/"oof_predictions.csv.gz",index=False,compression="gzip")
    pd.concat(folds_out).to_csv(out/"fold_manifest.csv.gz",index=False,compression="gzip")
    pd.concat([b for b in boots if len(b)]).to_csv(out/"gene_bootstrap_metrics.csv.gz",index=False,compression="gzip")
    performance.query("outcome != 'primary_q05'").to_csv(out/"sensitivity_outcomes.csv",index=False)
    # Previously used top-k definitions: add only the pre-specified indicator to the same baseline.
    top_rows=[]
    for name,q,pooled in analyses:
        fold=fold_cache[name]
        for k in [50,100,250,500]:
            feature=f"ig_discordant_top_{k}"
            q=q.copy();q[feature]=((q.human_abs_rank<=k)&(q.mouse_abs_rank<=k)&(q.ig_sign_discordant==1)).astype(float)
            row,_,_,_=comparison(q,name,"primary_q05",pooled,fold,BASE+[feature],bootstrap=False)
            row.update({"top_k":k,"ig_feature":feature,"flagged_genes":int(q[feature].sum())})
            top_rows.append(row)
    pd.DataFrame(top_rows).to_csv(out/"sensitivity_topk.csv",index=False)
    plot(performance,nested,fig)
    provenance={
      "analysis":"Bridge IG incremental value beyond conventional DE", "seed":SEED,"folds":N_FOLDS,"bootstrap_draws":N_BOOT,
      "source":{"path":str(source.relative_to(root)),"sha256":sha256(source)},
      "primary_outcome":"human and mouse DESeq2 BH q<0.05 with opposite log2FC signs",
      "outcome_guardrail":"DE signs, signed products, and signed agreement are excluded from every predictor",
      "baseline_features":BASE,"bridge_features":IG,
      "continuous_transforms":"log1p absolute log2FC; -log10 BH q; log1p baseMean; log1p(abs(IG)*1e6), then training-fold standardization",
      "cv":"5-fold stratified; pooled folds grouped by human ortholog so a gene and all phases remain in one fold",
      "model":"fixed L2 logistic regression, C=1, no tuning and no class weighting",
      "nested_test":"3-df likelihood ratio; IG-discordance OR uses HC3 covariance by phase and gene-cluster covariance pooled",
      "uncertainty":"paired nonparametric gene bootstrap of fixed out-of-fold predictions; pooled resamples genes with all phases",
      "uncertainty_limitation":"gene-resampling, not biological-sample uncertainty; upstream models were not rerun",
      "hallmark_sensitivity":"not run: 50 overlapping Hallmarks are not independent biological replicates and no nontrivial prespecified outcome was available",
      "upstream_rerun":False,
    }
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(performance.query("outcome=='primary_q05'").to_string(index=False));print("\nNested tests\n",nested.to_string(index=False))

if __name__ == "__main__":
    main()
