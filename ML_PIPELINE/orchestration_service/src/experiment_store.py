# orchestration_service/src/experiment_store.py
#
# Experiment records, formerly the separate experiment_service (gRPC, port 50055). Same file
# (experiments.json in EXPERIMENT_STORE_PATH) and the same fields, so existing records carry over.
# Now thread-safe, and saved atomically so a crash mid-write can't leave a half-written file.

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

UPDATABLE_FIELDS = ("name", "description", "dataset_id", "model_id", "feature_importance_id",
                    "kegg_analysis_id", "status", "metadata", "results")


class ExperimentStore:
    """Persistent storage for experiments (one JSON file)."""

    def __init__(self, store_path: str = "/app/experiments"):
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.experiments_file = self.store_path / "experiments.json"
        self._lock = threading.RLock()
        self.experiments: Dict[str, Dict] = {}
        self._load()
        logger.info(f"ExperimentStore at {self.store_path}: {len(self.experiments)} experiments")

    def _load(self):
        if self.experiments_file.exists():
            try:
                self.experiments = json.loads(self.experiments_file.read_text())
            except Exception as e:      # keep serving; the unreadable file is left untouched
                logger.error(f"Could not read {self.experiments_file}: {e}")
                self.experiments = {}

    def _save(self):
        fd, tmp = tempfile.mkstemp(dir=self.store_path, prefix=".experiments.", suffix=".json")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.experiments, f, indent=2)
            os.replace(tmp, self.experiments_file)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    def create_experiment(self, experiment_id: str, name: str, description: str,
                          metadata: Dict[str, str]) -> Dict:
        now = int(time.time())
        experiment = {
            "experiment_id": experiment_id, "name": name, "description": description,
            "created_at": now, "updated_at": now,
            "dataset_id": "", "model_id": "", "feature_importance_id": "", "kegg_analysis_id": "",
            "metadata": metadata, "status": "created", "results": {},
        }
        with self._lock:
            self.experiments[experiment_id] = experiment
            self._save()
        logger.info(f"Created experiment {experiment_id}: {name}")
        return experiment

    def update_experiment(self, experiment_id: str, **updates) -> Optional[Dict]:
        """Set the given non-empty fields; returns the updated record, or None if not found."""
        with self._lock:
            exp = self.experiments.get(experiment_id)
            if exp is None:
                return None
            for key, value in updates.items():
                if key in UPDATABLE_FIELDS and value not in (None, ""):
                    exp[key] = value
            exp["updated_at"] = int(time.time())
            self._save()
            return dict(exp)

    def get_experiment(self, experiment_id: str) -> Optional[Dict]:
        with self._lock:
            exp = self.experiments.get(experiment_id)
            return dict(exp) if exp else None

    def list_experiments(self, limit: int = 100, offset: int = 0,
                         filter_status: Optional[str] = None) -> List[Dict]:
        with self._lock:
            exps = [dict(e) for e in self.experiments.values()
                    if not filter_status or e.get("status") == filter_status]
        exps.sort(key=lambda e: e.get("created_at", 0), reverse=True)
        return exps[offset:offset + limit]

    def get_total_count(self, filter_status: Optional[str] = None) -> int:
        with self._lock:
            return sum(1 for e in self.experiments.values()
                       if not filter_status or e.get("status") == filter_status)

    def delete_experiment(self, experiment_id: str) -> bool:
        with self._lock:
            if self.experiments.pop(experiment_id, None) is None:
                return False
            self._save()
        logger.info(f"Deleted experiment {experiment_id}")
        return True
