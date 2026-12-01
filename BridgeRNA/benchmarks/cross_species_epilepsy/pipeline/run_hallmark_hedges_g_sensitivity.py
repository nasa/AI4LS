#!/usr/bin/env python3
"""Hedges-g sensitivity analysis for frozen MTLE Hallmark-head predictions.

Uses saved sample-level predictions only. No Bridge inference, head inference, or
pathway enrichment is performed. Disease effects are standardized within each
biological contrast using the pooled sample SD and exact small-sample correction.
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

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import pearsonr, spearmanr

PHASES = ["Acute", "Intermediate", "Chronic"]
COLS = ["Human MTLE", "Mouse acute", "Mouse intermediate", "Mouse chronic"]
FOCUS_GROUPS = {
    "Immune / injury response": [
        "TNF-alpha Signaling via NF-kB", "Inflammatory Response", "IL-6/JAK/STAT3 Signaling",
        "Interferon Gamma Response", "Interferon Alpha Response", "Complement",
        "Reactive Oxygen Species Pathway", "Apoptosis",
    ],
    "Remodeling / epileptogenesis": [
        "TGF-beta Signaling", "PI3K/AKT/mTOR  Signaling", "mTORC1 Signaling", "Hypoxia",
        "Angiogenesis", "Epithelial Mesenchymal Transition", "Unfolded Protein Response",
    ],
}


def clean_name(value: str) -> str:
    return value.replace("TNF-alpha", "TNFα").replace("NF-kB", "NF-κB")


def hedges_g(x: np.ndarray, case: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = x[case], x[~case]
    n1, n0 = len(a), len(b)
    df = n1 + n0 - 2
    pooled_var = ((n1 - 1) * a.var(0, ddof=1) + (n0 - 1) * b.var(0, ddof=1)) / df
    pooled_sd = np.sqrt(pooled_var)
    if np.any(pooled_sd <= 0) or not np.isfinite(pooled_sd).all():
        raise ValueError("Nonpositive or nonfinite pooled SD")
    d = (a.mean(0) - b.mean(0)) / pooled_sd
    # Exact unbiased correction J(df), rather than its common approximation.
    correction = np.exp(gammaln(df / 2) - .5 * np.log(df / 2) - gammaln((df - 1) / 2))
    return correction * d, pooled_sd, np.full(x.shape[1], correction)


def raw_delta(x: np.ndarray, case: np.ndarray) -> np.ndarray:
    return x[case].mean(0) - x[~case].mean(0)


def vector_metrics(h: np.ndarray, m: np.ndarray) -> dict[str, float]:
    return {
        "pearson": float(pearsonr(h, m).statistic),
        "spearman": float(spearmanr(h, m).statistic),
        "cosine": float(np.dot(h, m) / (np.linalg.norm(h) * np.linalg.norm(m))),
        "same_sign_fraction": float(np.mean(np.sign(h) == np.sign(m))),
        "human_norm": float(np.linalg.norm(h)),
        "mouse_norm": float(np.linalg.norm(m)),
    }


def load_scores(root: Path):
    scores = pd.read_parquet(root / "results/hallmark_head/strict_sample_hallmark_scores.parquet")
    order = (pd.read_csv(root / "results/hallmark_head/strict_individual_hallmarks.csv")
             .query("phase == 'Acute'")["hallmark"].tolist())
    human = (scores.query("species == 'human'")
             .pivot(index=["sample_id", "phenotype"], columns="hallmark", values="value")
             .reset_index())
    h = (human[order].to_numpy(float), human.phenotype.eq("case").to_numpy())
    mouse = {}
    for phase in PHASES:
        q = (scores.query("species == 'mouse' and phase == @phase")
             .pivot(index=["sample_id", "phenotype"], columns="hallmark", values="value")
             .reset_index())
        mouse[phase] = (q[order].to_numpy(float), q.phenotype.eq("case").to_numpy())
    assert h[1].sum() == 58 and (~h[1]).sum() == 10
    assert all(c.sum() == 6 and (~c).sum() == 6 for _, c in mouse.values())
    return order, h, mouse


def resample_groups(x: np.ndarray, case: np.ndarray, rng: np.random.Generator):
    i1, i0 = np.flatnonzero(case), np.flatnonzero(~case)
    return np.vstack([x[rng.choice(i1, len(i1), replace=True)],
                      x[rng.choice(i0, len(i0), replace=True)]]), np.r_[np.ones(len(i1), bool), np.zeros(len(i0), bool)]


def draw_matrix(ax, matrix: pd.DataFrame, title: str, label: str, show_y: bool):
    lim = float(np.abs(matrix.to_numpy()).max())
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xticks(range(4), COLS, rotation=25, ha="right")
    ax.set_yticks(range(len(matrix)), [clean_name(x) for x in matrix.index] if show_y else [])
    ax.tick_params(axis="y", length=0, labelsize=9); ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True); ax.set_yticks(np.arange(-.5, len(matrix), 1), minor=True)
    ax.grid(which="minor", color="white", lw=.65); ax.tick_params(which="minor", bottom=False, left=False)
    split = len(next(iter(FOCUS_GROUPS.values())))
    ax.axhline(split - .5, color="#303030", lw=1.4)
    for s in ax.spines.values(): s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=.045, pad=.025); cb.set_label(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261031)
    args = ap.parse_args(); root = args.benchmark_root.resolve()
    out = root / "results/hallmark_head"; figs = root / "figures/hallmark_head"; figs.mkdir(parents=True, exist_ok=True)
    order, (hx, hc), mouse = load_scores(root)
    hg, hsd, hj = hedges_g(hx, hc); hd = raw_delta(hx, hc)

    effects, summary = [], []
    observed = {}
    for phase in PHASES:
        mx, mc = mouse[phase]
        mg, msd, mj = hedges_g(mx, mc); md = raw_delta(mx, mc)
        observed[phase] = {"raw_delta": vector_metrics(hd, md), "hedges_g": vector_metrics(hg, mg)}
        for j, term in enumerate(order):
            effects.append({"phase": phase, "hallmark": term, "human_raw_delta": hd[j],
                            "mouse_raw_delta": md[j], "human_pooled_sd": hsd[j],
                            "mouse_pooled_sd": msd[j], "human_hedges_g": hg[j],
                            "mouse_hedges_g": mg[j], "human_correction_J": hj[j],
                            "mouse_correction_J": mj[j],
                            "direction_consistent": bool(np.sign(hg[j]) == np.sign(mg[j]))})

    rng = np.random.default_rng(args.seed)
    boot = {(phase, method, metric): np.empty(args.bootstrap)
            for phase in PHASES for method in ["raw_delta", "hedges_g"]
            for metric in observed[phase][method]}
    for r in range(args.bootstrap):
        bhx, bhc = resample_groups(hx, hc, rng)
        bhd = raw_delta(bhx, bhc); bhg = hedges_g(bhx, bhc)[0]
        for phase in PHASES:
            bmx, bmc = resample_groups(*mouse[phase], rng)
            for method, a, b in [("raw_delta", bhd, raw_delta(bmx, bmc)),
                                 ("hedges_g", bhg, hedges_g(bmx, bmc)[0])]:
                for metric, value in vector_metrics(a, b).items(): boot[(phase, method, metric)][r] = value
    for phase in PHASES:
        for method in ["raw_delta", "hedges_g"]:
            for metric, value in observed[phase][method].items():
                lo, hi = np.quantile(boot[(phase, method, metric)], [.025, .975])
                summary.append({"phase": phase, "method": method, "metric": metric,
                                "observed": value, "bootstrap_ci_low": lo, "bootstrap_ci_high": hi})
    effects = pd.DataFrame(effects); summary = pd.DataFrame(summary)
    effects.to_csv(out / "hedges_g_hallmark_effects.csv", index=False)
    summary.to_csv(out / "hedges_g_correspondence.csv", index=False)

    focus = [t for terms in FOCUS_GROUPS.values() for t in terms]
    acute = effects.query("phase == 'Acute'").set_index("hallmark")
    raw = pd.DataFrame(index=focus, columns=COLS, dtype=float)
    std = pd.DataFrame(index=focus, columns=COLS, dtype=float)
    raw[COLS[0]] = acute.loc[focus, "human_raw_delta"]
    std[COLS[0]] = acute.loc[focus, "human_hedges_g"]
    for phase, col in zip(PHASES, COLS[1:]):
        q = effects.query("phase == @phase").set_index("hallmark")
        raw[col] = q.loc[focus, "mouse_raw_delta"]
        std[col] = q.loc[focus, "mouse_hedges_g"]
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.1), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.22, right=.95, bottom=.16, top=.83, wspace=.22)
    draw_matrix(axes[0], raw, "Raw frozen-head differences", "Disease − matched control score", True)
    draw_matrix(axes[1], std, "Pooled-SD standardized effects", "Hedges' g", False)
    fig.suptitle("Does within-contrast variance explain the Hallmark-head discordance?",
                 fontsize=15, fontweight="bold")
    fig.text(.5, .035, "Hedges' g standardizes each disease−control contrast by its pooled biological-sample SD; signs are unchanged.",
             ha="center", fontsize=8.8)
    base = figs / "epilepsy_focused_hallmark_hedges_g_sensitivity"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(base.with_suffix("." + ext), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    provenance = {"analysis": "post-primary Hedges-g sensitivity", "upstream_rerun": False,
                  "input": str(out / "strict_sample_hallmark_scores.parquet"),
                  "definition": "Exact Hedges g = J(df)*(case mean-control mean)/pooled within-group sample SD",
                  "bootstrap": args.bootstrap, "seed": args.seed,
                  "units": {"human": "58 MTLE and 10 controls", "mouse": "6 kainate and 6 matched controls per phase"},
                  "interpretation": "Standardizes precision/dispersion; cannot reverse effect direction or validate cross-species transfer."}
    (out / "hedges_g_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.query("metric in ['spearman','cosine','same_sign_fraction']").to_string(index=False))


if __name__ == "__main__":
    main()
