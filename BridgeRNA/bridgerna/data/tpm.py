"""TPM arithmetic copied from the development species utility."""
import numpy as np
import pandas as pd
from typing import Dict

def counts_to_tpm(counts: pd.DataFrame, length_map: Dict[str, float]) -> pd.DataFrame:
    """Convert a gene x sample raw-count matrix to TPM using a gene_symbol -> exon_length_bp map.

    Genes missing from `length_map` (or with non-positive length) are dropped.
    """
    lengths_bp = pd.Series(length_map, dtype=np.float64).reindex(counts.index)
    keep_mask = lengths_bp.notna() & (lengths_bp > 0)
    counts = counts.loc[keep_mask]
    lengths_kb = (lengths_bp.loc[keep_mask] / 1000.0).astype(np.float32)

    rate = counts.div(lengths_kb, axis=0)
    denom = rate.sum(axis=0)
    tpm = rate.div(denom.replace(0, np.nan), axis=1) * 1e6
    return tpm.fillna(0.0).astype(np.float32)
