"""Canonical gene vocabulary used by the pretrained ExpressionPerformer."""

from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

from pathlib import Path
from typing import List

import pandas as pd

DEFAULT_CANONICAL_GENES_PATH = _external_asset('data/archs4/train_orthologs/canonical_genes.csv')


def norm_gene(value: object) -> str:
    """Normalize a gene identifier: strip Ensembl version suffix, upper-case."""
    return str(value).strip().split(".")[0].upper()


def load_canonical_genes(path: Path | str = DEFAULT_CANONICAL_GENES_PATH) -> List[str]:
    """Load the canonical gene list in the exact order the model expects.

    Order matters: this list defines column position 0..N-1 fed to the model.
    """
    canon_df = pd.read_csv(path)
    return list(dict.fromkeys(canon_df["gene_symbol"].astype(str).map(norm_gene)))
