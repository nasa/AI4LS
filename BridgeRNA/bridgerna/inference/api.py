"""Batched inference with explicit masking and preservation of observed values."""
import numpy as np
import torch
from ..data.preprocessing import vocabulary

def _validate(x, allow_mask):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(vocabulary()):
        raise ValueError("Expected samples × 15,165 genes in exact canonical order")
    if not np.isfinite(x).all() or not ((x >= 0) | ((x == -10) & allow_mask)).all():
        raise ValueError("Expected finite nonnegative log1p(TPM), or mask token -10")
    return x

@torch.inference_mode()
def _run(model, x, embedding=False, batch_size=1, normalize=False):
    if batch_size < 1: raise ValueError("batch_size must be positive")
    x = _validate(x, allow_mask=True)
    model.eval(); device = next(model.parameters()).device
    width = model.gene_embedding.embedding_dim if embedding else x.shape[1]
    chunks=[]
    for start in range(0,len(x),batch_size):
        batch=torch.as_tensor(x[start:start+batch_size],device=device)
        result=model.encode(batch,normalize=normalize) if embedding else model(batch)
        chunks.append(result.float().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty((0,width),dtype=np.float32)

def predict(model, expression, batch_size=1):
    """Raw reconstruction at every gene; outputs remain unconstrained log1p-space values."""
    return _run(model, expression, batch_size=batch_size)

def extract_embeddings(model, expression, batch_size=1, normalize=False):
    """Mean-pool final contextual gene vectors to 512 sample features."""
    return _run(model, expression, embedding=True, batch_size=batch_size, normalize=normalize)

def impute(model, expression, mask, batch_size=1):
    """Predict explicit missing positions; keep observed values unchanged.

    Zero expression is observed, not implicitly missing. Mask shape must equal
    expression shape. Do not renormalize TPM after masking.
    """
    x=_validate(expression,allow_mask=False); mask=np.asarray(mask)
    if mask.dtype != bool or mask.shape != x.shape: raise ValueError("mask must be a boolean array matching expression")
    masked=x.copy();masked[mask]=-10
    prediction=predict(model,masked,batch_size=batch_size)
    out=x.copy();out[mask]=prediction[mask]
    return out
