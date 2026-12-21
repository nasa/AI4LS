# src/tda.py
"""
Gene selection by topological data analysis (persistent homology), after test_tda.py:

1. prefilter: the `n_prefilter` genes with the highest median absolute deviation (MAD) across samples
2. distance between genes: 1 - Spearman correlation across samples
3. H0 persistent homology of the Vietoris-Rips filtration on those distances: the radius at which each
   connected component dies (merges into another). Takes epsilon so that `n_select` components remain.
4. the components at epsilon; from each, its medoid (smallest summed distance to the others) is kept, ranked
   by component size, then persistence, so taking the first k genes gives the k largest components.

H0 of a Rips filtration is exactly single-linkage clustering: the death radii are the merge heights of the
single-linkage dendrogram (the edges of the minimum spanning tree). So steps 3-4 use scipy's single linkage
for both, which gives the same diagram as ripser(maxdim=0) without the dense ripser computation (checked in
tests: identical death radii). If ripser is installed, `verify_with_ripser=True` compares them.

linkage "single" (default) is that H0 persistence. Single linkage chains: correlated modules merge early into one
large component, and the components left at epsilon are mostly genes that correlate with nothing, so the
selection favours isolated genes. linkage "average" or "complete" cuts the same Spearman-distance dendrogram
built with that linkage into n_select clusters instead (one medoid per co-expression module; not persistent
homology in the strict sense).

Input: samples x genes on a log-like scale (log2 CPM or VST). No labels are used.
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

logger = logging.getLogger(__name__)


def spearman_distance(X: np.ndarray) -> np.ndarray:
    """X: samples x genes. Returns the genes x genes matrix 1 - Spearman correlation (float32)."""
    R = rankdata(X, axis=0).astype(np.float32)
    R -= R.mean(axis=0)
    sd = np.sqrt((R ** 2).sum(axis=0))
    R /= np.where(sd > 0, sd, 1)
    D = 1.0 - R.T @ R
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, 2.0)


def tda_select(L: pd.DataFrame, n_select: int = 1000, n_prefilter: int = 5000,
               linkage_method: str = "single", verify_with_ripser: bool = False) -> Tuple[List[str], Dict]:
    """L: samples x genes. Returns (selected genes, info)."""
    V = L.to_numpy(dtype=float)
    mad = np.median(np.abs(V - np.median(V, axis=0)), axis=0)
    order = np.argsort(mad)[::-1]
    keep = order[:min(n_prefilter, len(order))]
    keep = keep[mad[keep] > 0]                         # constant genes have no correlation
    genes = L.columns[keep]
    if len(genes) <= n_select:
        return list(genes), {"n_prefilter": int(len(genes)), "n_selected": int(len(genes)),
                             "note": "prefilter left no more genes than requested: all kept"}
    D = spearman_distance(V[:, keep])
    if linkage_method not in ("single", "average", "complete"):
        raise ValueError(f"linkage must be single, average or complete, not {linkage_method!r}")
    cond = squareform(D, checks=False).astype(float)
    Z = linkage(cond, method="single")                 # H0 persistence: death radii = merge heights
    deaths = np.sort(Z[:, 2])
    eps = float(deaths[-n_select])                     # n_select components remain at this radius
    # Cut the tree into exactly n_select clusters (ties in radius broken by merge order) and rank them by size
    # (genes they represent), then persistence (the radius at which they merge into another), so the first k
    # genes represent the k largest co-expression components (nested for any k). Persistence alone would put
    # genes that correlate with nothing first: they are far from everything, so they merge last.
    Zc = Z if linkage_method == "single" else linkage(cond, method=linkage_method)
    n = len(genes)
    merged_at = np.full(2 * n - 1, np.inf)               # node -> radius at which it is merged into another
    for j, (a, b, h, _) in enumerate(Zc):
        merged_at[int(a)] = merged_at[int(b)] = j
    cut = n - n_select                                    # merges below the cut are inside clusters
    nodes = [v for v in range(n + cut) if merged_at[v] >= cut]
    children = {n + j: (int(Zc[j, 0]), int(Zc[j, 1])) for j in range(cut)}

    def leaves(v):
        out, stack = [], [v]
        while stack:
            x = stack.pop()
            if x < n:
                out.append(x)
            else:
                stack.extend(children[x])
        return np.array(out)

    death = {v: float(Zc[int(merged_at[v]), 2]) for v in nodes}
    chosen, sizes, persist = [], [], []
    for v in sorted(nodes, key=lambda v: (-len(leaves(v)), -death[v])):
        members = leaves(v)
        sizes.append(len(members))
        persist.append(death[v])
        if len(members) == 1:
            chosen.append(genes[members[0]])
        else:
            chosen.append(genes[members[np.argmin(D[np.ix_(members, members)].sum(axis=1))]])
    sizes = np.array(sizes)
    info = {"linkage": linkage_method, "n_prefilter": int(len(genes)), "n_selected": len(chosen), "epsilon": eps,
            "n_components": int(len(sizes)), "largest_component": int(sizes.max()),
            "singletons": int((sizes == 1).sum()),
            "genes_in_largest_component_share": round(float(sizes.max() / len(genes)), 3),
            "persistence_median": float(np.median(deaths)), "persistence_max": float(deaths[-1])}
    if verify_with_ripser:
        from ripser import ripser
        dg = ripser(D.astype(float), distance_matrix=True, maxdim=0)["dgms"][0]
        r_deaths = np.sort(dg[np.isfinite(dg[:, 1]), 1])
        info["ripser_max_abs_diff"] = float(np.max(np.abs(r_deaths - deaths)))
    logger.info(f"TDA: {info}")
    return [str(g) for g in chosen], info
