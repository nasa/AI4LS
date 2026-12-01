"""Train a prediction head on synthetic inputs with a frozen BRIDGE backbone."""
import argparse
import numpy as np
import torch
from bridgerna import from_pretrained, vocabulary, impute, extract_embeddings
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle',default='nasa-compbio/NASA-BridgeRNA-Foundation-Model')
p.add_argument('--device',default='cpu')
args=p.parse_args()
from bridgerna.model.downstream import FrozenBackbonePredictor
model=FrozenBackbonePredictor(from_pretrained(args.bundle,device=args.device),output_dim=2)
model.train();x=torch.zeros((1,len(vocabulary())),device=args.device)
optimizer=torch.optim.AdamW(model.head.parameters(),lr=1e-3)
loss=torch.nn.functional.cross_entropy(model(x),torch.tensor([0],device=args.device))
optimizer.zero_grad();loss.backward();optimizer.step()
assert all(p.grad is None for p in model.backbone.parameters())
print({"head_training_smoke_loss":float(loss.detach()),"synthetic_example":True})
