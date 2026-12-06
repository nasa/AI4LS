"""
tabpfn_runner.py: one TabPFN analysis, independent of gRPC (so it can be tested directly).

Steps
  1. Genes = numeric columns other than the target. Same stratified train/test split as the ML ensemble
     (sklearn train_test_split with the run's test_size and random_state), so test accuracies compare.
  2. Fit TabPFN on the training samples (optionally log1p first, inside the model pipeline), score the
     test samples.
  3. Gene importance: permutation importance on the test samples (drop in score when a gene is shuffled),
     optionally with the label-permutation significance test the ML ensemble uses.
  4. Optionally leave-one-study-out: refit on all studies but one, predict that one.

TabPFN's weights download on first use and need a Prior Labs API key (TABPFN_TOKEN, after accepting the
model license at https://ux.priorlabs.ai) plus a Hugging Face read token (HF_TOKEN, after accepting the
terms on the model's Hugging Face page). They are cached in TABPFN_MODEL_CACHE_DIR.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.group_evaluation import leave_one_group_out
from src.significance import permutation_importances, permutation_test

logger = logging.getLogger(__name__)

VERSIONS = ("v3.5", "v3.5-fast", "v3", "v2.6", "v2.5", "v2")


def make_tabpfn(model_version: str = "v3.5", n_estimators: int = 0, random_state: int = 0):
    """A TabPFN classifier for the requested checkpoint, on CPU unless a GPU is visible."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    version = {m.value: m for m in ModelVersion}.get(model_version)
    if version is None:
        raise ValueError(f"model_version must be one of {[m.value for m in ModelVersion]}")
    kwargs = {"random_state": random_state}
    if n_estimators:
        kwargs["n_estimators"] = int(n_estimators)
    return TabPFNClassifier.create_default_for_version(version, **kwargs)


def _gene_columns(df: pd.DataFrame, target: str):
    return [c for c in df.select_dtypes(include="number").columns if c != target]


def _metrics(model, X, y) -> Dict[str, float]:
    pred = np.asarray(model.predict(X))
    out = {"accuracy": float(accuracy_score(y, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if y.nunique() > 1 else float("nan"),
           "f1_weighted": float(f1_score(y, pred, average="weighted"))}
    try:
        proba = np.asarray(model.predict_proba(X))
        classes = np.asarray(model.classes_)
        onehot = (np.asarray(y)[:, None] == classes[None, :]).astype(float)
        out["brier"] = float(((proba - onehot) ** 2).sum(axis=1).mean())
        if len(classes) == 2 and y.nunique() == 2:
            out["roc_auc"] = float(roc_auc_score(y, proba[:, 1]))
    except Exception as e:                                  # noqa: BLE001
        logger.warning(f"probability metrics skipped: {e}")
    return out


def run_tabpfn(df: pd.DataFrame, target_column: str, test_size: float = 0.2, random_state: int = 42,
               log_transform: bool = True, model_version: str = "v3.5", n_estimators: int = 0,
               importance_repeats: int = 5, n_permutations: int = 0, alpha: float = 0.05,
               scoring: str = "brier", sample_groups: Optional[Dict[str, str]] = None, loso: bool = True,
               make_model: Optional[Callable] = None) -> Dict:
    """Returns a plain dict (see TabPFNResponse). make_model() -> estimator; defaults to TabPFN."""
    t0 = time.time()
    notes = []
    if target_column not in df.columns:
        raise ValueError(f"target column {target_column!r} not in the dataset")
    df = df[df[target_column].notna()]
    genes = _gene_columns(df, target_column)
    if not genes:
        raise ValueError("no numeric gene columns in the dataset")
    X = df[genes].astype(float)
    X.index = X.index.map(str)
    y = df[target_column].copy()
    y.index = X.index
    if y.nunique() < 2:
        raise ValueError(f"the target has one class only ({y.unique().tolist()})")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state,
                                                        stratify=y)
    factory = make_model or (lambda: make_tabpfn(model_version, n_estimators, random_state))
    steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log_transform else []
    model = Pipeline(steps + [("model", factory())])
    logger.info(f"TabPFN {model_version}: {len(X_train)} training, {len(X_test)} test samples, {len(genes)} genes")
    model.fit(X_train, y_train)
    metrics = _metrics(model, X_test, y_test)
    logger.info(f"Test metrics: {metrics} ({time.time() - t0:.0f} s)")

    # Gene importance on the test samples
    if scoring == "brier" and not hasattr(model, "predict_proba"):
        scoring = "accuracy"
    if n_permutations > 0:
        res = permutation_test(model, X_train, y_train, X_test, y_test, n_permutations=n_permutations,
                               n_repeats=importance_repeats, alpha=alpha, scoring=scoring,
                               random_state=random_state, n_jobs=int(os.environ.get("TABPFN_PERM_N_JOBS", "1")))
        table = res["table"]
        notes.append(f"Significance: {n_permutations} label permutations, BH padj < {alpha}: "
                     f"{res['metadata']['n_significant']} genes")
    else:
        rng = np.random.default_rng(random_state)
        imp = permutation_importances(model, X_test, np.asarray(y_test), importance_repeats, rng, scoring)
        table = pd.DataFrame({"feature_name": genes, "importance": imp, "pvalue": np.nan, "padj": np.nan,
                              "significant": False})
        table = table.sort_values("importance", ascending=False).reset_index(drop=True)
        table["rank"] = np.arange(1, len(table) + 1)
    logger.info(f"Importance done ({time.time() - t0:.0f} s)")

    out = {"success": True, "model_version": model_version, "test_metrics": metrics,
           "importances": [{"gene": str(r.feature_name), "importance": float(r.importance),
                            "pvalue": float(r.pvalue), "padj": float(r.padj), "significant": bool(r.significant),
                            "rank": int(r.rank)} for r in table.itertuples()],
           "n_train": len(X_train), "n_test": len(X_test), "n_genes": len(genes),
           "n_significant": int(table["significant"].sum()), "importance_scoring": scoring,
           "test_samples": list(X_test.index), "loso_accuracy": float("nan"),
           "loso_balanced_accuracy": float("nan"), "loso_per_study": [], "notes": notes}

    if loso and sample_groups:
        groups = pd.Series([sample_groups.get(s) for s in X.index], index=X.index)
        if groups.nunique() >= 2:
            r = leave_one_group_out(model, X, y, groups, n_jobs=1)
            out.update({"loso_accuracy": r.get("loso_accuracy", float("nan")),
                        "loso_balanced_accuracy": r.get("loso_balanced_accuracy", float("nan")),
                        "loso_per_study": r["per_study"]})
        else:
            notes.append("Leave-one-study-out skipped: fewer than two studies")
    out["runtime_seconds"] = round(time.time() - t0, 1)
    return out
