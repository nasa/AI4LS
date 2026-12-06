# orchestration_service/src/clients/tabpfn_client.py
"""Client for tabpfn_service. Stubs: src/generated/tabpfn_service_pb2*.py, made from
tabpfn_service/proto/tabpfn_service.proto the usual way (import fixed to `from src.generated import ...`)."""
import io
import json
import logging
import math
from typing import Dict, Optional

import grpc
import pandas as pd

from src.generated import tabpfn_service_pb2
from src.generated.tabpfn_service_pb2_grpc import TabPFNServiceStub

logger = logging.getLogger(__name__)
MAX_MESSAGE = 1024 * 1024 * 1024


def _num(x: float) -> Optional[float]:
    return None if x is None or math.isnan(x) else float(x)


class TabPFNServiceClient:
    def __init__(self, service_url: str):
        self.service_url = service_url
        self.channel = grpc.insecure_channel(service_url, options=[
            ("grpc.max_send_message_length", MAX_MESSAGE),
            ("grpc.max_receive_message_length", MAX_MESSAGE),
            ("grpc.keepalive_time_ms", 60_000),           # TabPFN on CPU can run for a long time
            ("grpc.keepalive_permit_without_calls", 1),
        ])
        self.stub = TabPFNServiceStub(self.channel)

    def run_tabpfn(self, df: pd.DataFrame, analysis_id: str, target_column: str, test_size: float,
                   random_state: int, log_transform: bool, cfg, sample_groups: Optional[Dict[str, str]] = None
                   ) -> Dict:
        """df: samples x (genes + target), index = sample ids. cfg: TabPFNConfig.
        Returns a plain dict; success=False on failure."""
        buf = io.BytesIO()
        df.to_parquet(buf, index=True)
        request = tabpfn_service_pb2.TabPFNRequest(
            analysis_id=analysis_id, dataset_parquet=buf.getvalue(), target_column=target_column,
            test_size=test_size, random_state=random_state or 0, log_transform=log_transform,
            model_version=cfg.model_version, n_estimators=cfg.n_estimators,
            importance_repeats=cfg.importance_repeats, n_permutations=cfg.n_permutations, alpha=cfg.alpha,
            scoring=cfg.scoring, sample_groups_json=json.dumps(sample_groups or {}),
            loso=bool(cfg.loso and sample_groups), timeout_seconds=int(cfg.timeout_minutes * 60))
        try:
            r = self.stub.RunTabPFN(request, timeout=cfg.timeout_minutes * 60 + 300)
        except grpc.RpcError as e:
            logger.error(f"gRPC error in run_tabpfn: {e.code()} - {e.details()}")
            return {"success": False, "error": f"{e.code().name}: {e.details()}"}
        if not r.success:
            return {"success": False, "error": r.error_message, "runtime_seconds": r.runtime_seconds}
        return {
            "success": True, "model_version": r.model_version,
            "test_metrics": dict(r.test_metrics),
            "importances": [{"gene": g.gene, "importance": g.importance, "pvalue": _num(g.pvalue),
                             "padj": _num(g.padj), "significant": g.significant, "rank": g.rank}
                            for g in r.importances],
            "loso_accuracy": _num(r.loso_accuracy), "loso_balanced_accuracy": _num(r.loso_balanced_accuracy),
            "loso_per_study": [{"study": s.study, "n": s.n, "accuracy": _num(s.accuracy),
                                "balanced_accuracy": _num(s.balanced_accuracy), "skipped": s.skipped or None}
                               for s in r.loso_per_study],
            "n_train": r.n_train, "n_test": r.n_test, "n_genes": r.n_genes, "n_significant": r.n_significant,
            "importance_scoring": r.importance_scoring, "runtime_seconds": r.runtime_seconds,
            "notes": list(r.notes), "test_samples": list(r.test_samples),
        }

    def close(self):
        self.channel.close()
