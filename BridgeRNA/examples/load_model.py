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
print({"parameters":sum(p.numel() for p in model.parameters()),"genes":len(vocabulary())})
