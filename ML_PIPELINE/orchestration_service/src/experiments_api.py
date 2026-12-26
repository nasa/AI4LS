# orchestration_service/src/experiments_api.py
#
# REST endpoints for experiment records, replacing the experiment_service's gRPC methods:
#
#   POST   /experiments                 CreateExperiment   {name, description, metadata}
#   GET    /experiments                 ListExperiments    ?limit=100&offset=0&status=...
#   GET    /experiments/{id}            GetExperiment
#   PATCH  /experiments/{id}            UpdateExperiment   {dataset_id, model_id, feature_importance_id,
#                                                           kegg_analysis_id, status, results, ...}
#   DELETE /experiments/{id}            DeleteExperiment

import logging
import os
import uuid
from functools import lru_cache
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.experiment_store import ExperimentStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/experiments", tags=["experiments"])


@lru_cache(maxsize=1)
def store() -> ExperimentStore:
    return ExperimentStore(os.environ.get("EXPERIMENT_STORE_PATH", "/app/experiments"))


class ExperimentCreate(BaseModel):
    name: str
    description: str = ""
    metadata: Dict[str, str] = Field(default_factory=dict)


class ExperimentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    dataset_id: Optional[str] = None
    model_id: Optional[str] = None
    feature_importance_id: Optional[str] = None
    kegg_analysis_id: Optional[str] = None
    status: Optional[str] = None            # e.g. "running", "completed", "failed"
    metadata: Optional[Dict[str, str]] = None
    results: Optional[Dict[str, Any]] = None  # e.g. {"top_features": [...], "top_pathways": [...]}


class ExperimentList(BaseModel):
    experiments: List[Dict[str, Any]]
    total_count: int


@router.post("", status_code=201)
def create_experiment(body: ExperimentCreate) -> Dict[str, Any]:
    experiment_id = f"exp_{uuid.uuid4().hex[:12]}"
    return store().create_experiment(experiment_id, body.name, body.description, body.metadata)


@router.get("", response_model=ExperimentList)
def list_experiments(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                     status: Optional[str] = None) -> ExperimentList:
    s = store()
    return ExperimentList(experiments=s.list_experiments(limit, offset, status),
                          total_count=s.get_total_count(status))


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> Dict[str, Any]:
    exp = store().get_experiment(experiment_id)
    if exp is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return exp


@router.patch("/{experiment_id}")
def update_experiment(experiment_id: str, body: ExperimentUpdate) -> Dict[str, Any]:
    exp = store().update_experiment(experiment_id, **body.model_dump(exclude_none=True))
    if exp is None:
        raise HTTPException(404, f"Experiment {experiment_id} not found")
    return exp


@router.delete("/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: str) -> None:
    if not store().delete_experiment(experiment_id):
        raise HTTPException(404, f"Experiment {experiment_id} not found")
