"""Minimal trainable head on frozen BridgeRNA sample embeddings."""
import torch
from torch import nn
class FrozenBackbonePredictor(nn.Module):
    def __init__(self, backbone, output_dim):
        super().__init__();self.backbone=backbone
        for p in backbone.parameters():p.requires_grad_(False)
        self.head=nn.Linear(backbone.gene_embedding.embedding_dim,output_dim)
        parameter=next(backbone.parameters())
        self.head.to(device=parameter.device,dtype=parameter.dtype)
    def train(self, mode=True):
        super().train(mode);self.backbone.eval();return self
    def forward(self,x):
        with torch.no_grad():z=self.backbone.encode(x)
        return self.head(z)
