# src/tabpfn_models.py
"""Settings for the TabPFN step (tabpfn_service). Used as PipelineConfig.tabpfn."""
from typing import Literal

from pydantic import BaseModel, Field


class TabPFNConfig(BaseModel):
    enabled: bool = False
    # TabPFN checkpoint. 3.5 = current default; 3.5-fast is smaller and faster (helps on CPU). 2.5-3.5 have
    # non-commercial licenses; v2 is Apache 2.0 + attribution but was trained for <= 500 features.
    model_version: Literal["v3.5", "v3.5-fast", "v3", "v2.6", "v2.5", "v2"] = "v3.5"
    n_estimators: int = Field(4, ge=0, le=32)     # TabPFN's internal ensemble; fewer = faster on CPU; 0 = its default
    # Gene importance: permutation importance on the held-out test samples (same samples as the ML ensemble)
    importance_repeats: int = Field(5, ge=1, le=50)
    scoring: Literal["brier", "accuracy"] = "brier"
    # Label-permutation significance test like the ML ensemble's. Each permutation refits TabPFN and redoes
    # the importance, which is slow on CPU: 0 = off; ~20 gives p-values down to about 1/(20 x genes).
    n_permutations: int = Field(0, ge=0, le=1000)
    alpha: float = Field(0.05, gt=0, le=1)
    loso: bool = True                              # leave-one-study-out evaluation (needs >= 2 studies)
    # Notebook: which genes count as TabPFN's genes
    #   "top_n":       the top_n genes by importance (with importance > 0)
    #   "significant": genes passing the significance test (needs n_permutations > 0); can be empty
    gene_set: Literal["top_n", "significant"] = "top_n"
    top_n: int = Field(50, ge=1)
    timeout_minutes: int = Field(240, ge=1)
