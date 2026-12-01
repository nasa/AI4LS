"""Optional frozen GTEx-trained 512→50 ridge readout."""
import numpy as np

def score_hallmarks(embeddings, head_path):
    """Return scores and names; readout weights are a separately approved artifact.

    Scores predict GTEx-standardized expression rank means, not probabilities,
    GSEA scores or independently validated mouse pathway activities.
    """
    with np.load(head_path,allow_pickle=False) as h:
        x=np.asarray(embeddings,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=512 or not np.isfinite(x).all():raise ValueError("Expected finite samples × 512")
        mean,scale,weight,bias=(h[k] for k in ['mean','scale','weight','bias'])
        if mean.shape!=(512,) or scale.shape!=(512,) or weight.shape!=(50,512) or bias.shape!=(50,) or (scale<=0).any():raise ValueError("Invalid frozen head dimensions")
        return ((x-mean)/scale)@weight.T+bias,h['hallmarks'].astype(str).tolist()
