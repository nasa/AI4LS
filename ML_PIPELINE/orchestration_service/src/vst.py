# src/vst.py
"""
Variance-stabilizing transformation of RNA-seq counts, following DESeq2's varianceStabilizingTransformation
(blind = TRUE, fitType = "parametric"), in Python so the orchestration service needs no R:

1. size factors: median-of-ratios (genes with a non-zero count in every sample)
2. per-gene dispersion: method-of-moments on normalized counts
3. dispersion trend: disp(mu) = asymptDisp + extraPois / mu, a gamma-family fit with outlier genes removed and
   refit until the coefficients settle (as DESeq2's parametricDispersionFit)
4. VST of normalized counts q: log2((1 + extraPois + 2*asymptDisp*q + 2*sqrt(asymptDisp*q*(1 + extraPois +
   asymptDisp*q))) / (4*asymptDisp))

No labels are used (blind). Values are on a log2-like scale whose variance no longer depends on the mean.
"""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def size_factors(counts: np.ndarray) -> np.ndarray:
    """counts: samples x genes. DESeq2's median-of-ratios size factors."""
    pos = np.all(counts > 0, axis=0)
    if pos.sum() < 10:                                  # too few genes expressed everywhere: library sizes
        lib = counts.sum(axis=1)
        return lib / np.exp(np.mean(np.log(lib)))
    logc = np.log(counts[:, pos])
    loggeo = logc.mean(axis=0)
    return np.exp(np.median(logc - loggeo, axis=1))


def _fit_parametric(mu: np.ndarray, disp: np.ndarray) -> Tuple[float, float]:
    """disp ~ a0 + a1/mu with gamma errors (IRLS, identity link), dropping genes whose disp/fit is outside
    (1e-4, 15) and refitting, as DESeq2 does."""
    good = (disp > 1e-8) & np.isfinite(disp) & (mu > 0)
    a = np.array([0.1, 1.0])
    for _ in range(10):
        m, d = mu[good], disp[good]
        A = np.column_stack([np.ones_like(m), 1.0 / m])
        coef = a.copy()
        for _ in range(25):                             # IRLS for gamma family, identity link: weights 1/fit^2
            fit = np.maximum(A @ coef, 1e-8)
            w = 1.0 / fit ** 2
            new = np.linalg.lstsq(A * np.sqrt(w)[:, None], d * np.sqrt(w), rcond=None)[0]
            if np.all(np.abs(new - coef) <= 1e-6 * (np.abs(coef) + 1e-8)):
                coef = new
                break
            coef = new
        if coef[0] <= 0 or coef[1] < 0:
            raise ValueError(f"dispersion trend fit gave non-positive coefficients {coef}")
        ratio = disp / (coef[0] + coef[1] / np.maximum(mu, 1e-8))
        new_good = (disp > 1e-8) & (mu > 0) & (ratio > 1e-4) & (ratio < 15)
        converged = np.sum(np.log(coef / a) ** 2) < 1e-6
        a, good = coef, new_good
        if converged:
            break
    return float(a[0]), float(a[1])


def vst(counts: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """counts: samples x genes (raw counts). Returns (VST values, same shape; info)."""
    K = counts.to_numpy(dtype=float)
    sf = size_factors(K)
    Q = K / sf[:, None]
    mu = Q.mean(axis=0)
    var = Q.var(axis=0, ddof=1)
    xim = np.mean(1.0 / sf)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = (var - xim * mu) / mu ** 2
    use = mu > 0
    a0, a1 = _fit_parametric(mu[use], np.where(np.isfinite(disp[use]), disp[use], 0))
    V = np.log2((1 + a1 + 2 * a0 * Q + 2 * np.sqrt(a0 * Q * (1 + a1 + a0 * Q))) / (4 * a0))
    info = {"asymptDisp": a0, "extraPois": a1, "size_factor_range": [float(sf.min()), float(sf.max())]}
    logger.info(f"VST: dispersion trend {a0:.4f} + {a1:.3f}/mean; size factors {sf.min():.2f}-{sf.max():.2f}")
    return pd.DataFrame(V, index=counts.index, columns=counts.columns), info


def log2_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=1).replace(0, np.nan)
    return np.log2(counts.div(lib, axis=0) * 1e6 + 1)
