"""Runnable synthetic API example; not a scientific evaluation."""
import argparse
import numpy as np
import torch
from bridgerna import from_pretrained, vocabulary, impute, extract_embeddings
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle',default='nasa-compbio/NASA-BridgeRNA-Foundation-Model')
p.add_argument('--device',default='cpu')
args=p.parse_args()
model=from_pretrained(args.bundle,device=args.device)
x=np.log1p(np.random.default_rng(42).lognormal(0,1,(1,len(vocabulary())))).astype(np.float32)
mask=np.zeros(x.shape,dtype=bool);mask[:,::7]=True
out=impute(model,x,mask)
assert np.array_equal(out[~mask],x[~mask])
print({"shape":out.shape,"masked_genes":int(mask.sum()),"synthetic_example":True})
