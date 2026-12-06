"""gRPC servicer for TabPFN. One analysis at a time (TabPFN on CPU uses every core)."""
import io
import json
import logging
import math
import os
import threading
import time
import traceback
import uuid

import pandas as pd

from src import tabpfn_service_pb2, tabpfn_service_pb2_grpc
from src.tabpfn_runner import run_tabpfn

logger = logging.getLogger(__name__)

MAX_CONCURRENT = int(os.environ.get("TABPFN_MAX_CONCURRENT", "1"))


def _f(x):
    return float("nan") if x is None else float(x)


class TabPFNServiceImpl(tabpfn_service_pb2_grpc.TabPFNServiceServicer):
    def __init__(self):
        self._slots = threading.Semaphore(MAX_CONCURRENT)
        have_token = bool(os.environ.get("TABPFN_TOKEN"))
        have_hf = bool(os.environ.get("HF_TOKEN"))
        logger.info(f"TabPFNService ready (max {MAX_CONCURRENT} concurrent; TABPFN_TOKEN "
                    f"{'set' if have_token else 'NOT set'}; HF_TOKEN {'set' if have_hf else 'NOT set'}; "
                    f"weights cache {os.environ.get('TABPFN_MODEL_CACHE_DIR', '(default)')})")

    def RunTabPFN(self, request, context):
        analysis_id = request.analysis_id or uuid.uuid4().hex[:12]
        t0 = time.time()
        try:
            df = pd.read_parquet(io.BytesIO(request.dataset_parquet))
            groups = json.loads(request.sample_groups_json) if request.sample_groups_json else None
            logger.info(f"[{analysis_id}] {df.shape[0]} samples x {df.shape[1]} columns; waiting for a slot")
            with self._slots:
                res = run_tabpfn(
                    df, request.target_column,
                    test_size=request.test_size or 0.2, random_state=request.random_state,
                    log_transform=request.log_transform, model_version=request.model_version or "v3.5",
                    n_estimators=request.n_estimators, importance_repeats=request.importance_repeats or 5,
                    n_permutations=request.n_permutations, alpha=request.alpha or 0.05,
                    scoring=request.scoring or "brier", sample_groups=groups, loso=request.loso)
        except Exception as e:                                       # noqa: BLE001
            logger.error(f"[{analysis_id}] TabPFN failed: {e}\n{traceback.format_exc()}")
            msg = f"{type(e).__name__}: {e}"
            if "gated" in msg.lower() or "license" in msg.lower() or "TABPFN_TOKEN" in msg:
                msg += ("\n\nTabPFN's weights need TABPFN_TOKEN (Prior Labs API key, license accepted at "
                        "https://ux.priorlabs.ai) and HF_TOKEN (Hugging Face read token, terms accepted on the "
                        "model's page) in the tabpfn_service environment.")
            return tabpfn_service_pb2.TabPFNResponse(success=False, error_message=msg,
                                                     runtime_seconds=time.time() - t0)

        logger.info(f"[{analysis_id}] done in {res['runtime_seconds']} s: test accuracy "
                    f"{res['test_metrics'].get('accuracy')}, LOSO {res['loso_accuracy']}")
        return tabpfn_service_pb2.TabPFNResponse(
            success=True, model_version=res["model_version"],
            test_metrics={k: float(v) for k, v in res["test_metrics"].items() if v is not None},
            importances=[tabpfn_service_pb2.GeneImportance(**g) for g in res["importances"]],
            loso_accuracy=_f(res["loso_accuracy"]), loso_balanced_accuracy=_f(res["loso_balanced_accuracy"]),
            loso_per_study=[tabpfn_service_pb2.StudyResult(
                study=str(p["study"]), n=int(p["n"]), accuracy=_f(p.get("accuracy")),
                balanced_accuracy=_f(p.get("balanced_accuracy")), skipped=p.get("skipped") or "")
                for p in res["loso_per_study"]],
            n_train=res["n_train"], n_test=res["n_test"], n_genes=res["n_genes"],
            n_significant=res["n_significant"], importance_scoring=res["importance_scoring"],
            runtime_seconds=res["runtime_seconds"], notes=res["notes"], test_samples=res["test_samples"])
