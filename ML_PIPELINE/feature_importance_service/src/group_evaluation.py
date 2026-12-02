"""
group_evaluation.py  ->  feature_importance_service/src/group_evaluation.py

Leave-one-study-out (leave-one-group-out) evaluation of a trained model: for every study, refit a clone
of the model (same hyperparameters, same in-model log/scale steps) on all the other studies and predict
the held-out study. A model that learned a real flight signal keeps its accuracy on a study it has never
seen; a model that learned study-specific structure drops toward chance (balanced accuracy 0.5).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score

logger = logging.getLogger(__name__)


def _single_thread(est):
    try:
        params = est.get_params()
        # only where n_jobs is set to use several cores (None already means one; setting it can warn)
        upd = {k: 1 for k, v in params.items() if (k == "n_jobs" or k.endswith("__n_jobs")) and v not in (None, 1)}
        if upd:
            est.set_params(**upd)
    except Exception:
        pass
    return est


def _one_fold(model, X, y, groups, study):
    test = (groups == study).to_numpy()
    y_train = y[~test]
    out = {"study": str(study), "n": int(test.sum()),
           "n_per_class": {str(k): int(v) for k, v in y[test].value_counts().items()}}
    if y_train.nunique() < 2:
        return {**out, "skipped": "the other studies have only one class"}, None
    m = _single_thread(clone(model))
    m.fit(X[~test], y_train)
    pred = pd.Series(np.asarray(m.predict(X[test])), index=X.index[test])
    out["accuracy"] = float(accuracy_score(y[test], pred))
    if y[test].nunique() > 1:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y[test], pred))
    return out, pred


def leave_one_group_out(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_jobs=None) -> Dict:
    """groups: one study label per row of X (NaN = sample left out). Returns
    {"per_study": [...], "loso_accuracy", "loso_balanced_accuracy", "n_studies", "n_samples", "seconds"};
    the pooled numbers are over every held-out prediction."""
    t0 = time.time()
    keep = groups.notna().to_numpy()
    X, y, groups = X[keep], y[keep], groups[keep].astype(str)
    studies = sorted(groups.unique())
    if len(studies) < 2:
        raise ValueError(f"leave-one-study-out needs at least two studies (got {len(studies)})")
    n_jobs = n_jobs if n_jobs is not None else int(os.environ.get("FI_PERM_N_JOBS", "4"))
    if n_jobs == 1:
        folds = [_one_fold(model, X, y, groups, s) for s in studies]
    else:
        from joblib import Parallel, delayed
        try:
            import sys
            try:
                import cloudpickle
            except ImportError:
                from joblib.externals import cloudpickle
            cloudpickle.register_pickle_by_value(sys.modules[__name__])
        except Exception:
            pass
        try:
            folds = Parallel(n_jobs=min(n_jobs if n_jobs > 0 else len(studies), len(studies)))(
                delayed(_one_fold)(model, X, y, groups, s) for s in studies)
        except Exception as e:
            logger.warning(f"Parallel leave-one-study-out failed ({e}); running serially")
            folds = [_one_fold(model, X, y, groups, s) for s in studies]
    per_study = [f for f, _ in folds]
    preds = [p for _, p in folds if p is not None]
    out = {"per_study": per_study, "n_studies": len(studies), "n_samples": int(len(y))}
    if preds:
        pred = pd.concat(preds)
        truth = y.loc[pred.index]
        out["loso_accuracy"] = float(accuracy_score(truth, pred))
        out["loso_balanced_accuracy"] = float(balanced_accuracy_score(truth, pred))
    out["seconds"] = round(time.time() - t0, 1)
    logger.info(f"Leave-one-study-out over {len(studies)} studies: accuracy {out.get('loso_accuracy', float('nan')):.3f}, "
                f"balanced {out.get('loso_balanced_accuracy', float('nan')):.3f} in {out['seconds']} s")
    return out
