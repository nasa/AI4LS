import numpy as np,torch,pytest
from bridgerna import impute,predict,extract_embeddings
from bridgerna.model.downstream import FrozenBackbonePredictor
from bridgerna.inference.reconstruction import score_masked_rows
class Toy(torch.nn.Module):
 def __init__(self):
  super().__init__();self.gene_embedding=torch.nn.Embedding(15165,512);self.p=torch.nn.Parameter(torch.tensor(2.))
 def forward(self,x):return x*0+self.p
 def encode(self,x,normalize=False):return torch.ones((len(x),512),device=x.device)*self.p

def test_missing_is_explicit_and_observed_unchanged():
 x=np.zeros((1,15165),np.float32);mask=np.zeros_like(x,dtype=bool);mask[:,3]=True
 y=impute(Toy(),x,mask);assert y[0,3]==2;assert np.array_equal(y[~mask],x[~mask]);assert extract_embeddings(Toy(),x).shape==(1,512)

def test_input_contract():
 for x in [np.zeros((1,3)),np.full((1,15165),-1),np.full((1,15165),np.nan)]:
  with pytest.raises(ValueError):predict(Toy(),x)

def test_metrics_ignore_observed_entries():
 truth=np.array([[0.,1.,2.,3.]]);pred=np.array([[999.,1.,2.,3.]])
 p,s,m=score_masked_rows(truth,pred,[1,2,3]);assert np.allclose([p[0],s[0],m[0]],[1,1,0])
 _,s,_=score_masked_rows(truth,np.ones_like(truth),[1,2,3]);assert np.isnan(s[0])

def test_only_downstream_head_receives_gradients():
 m=FrozenBackbonePredictor(Toy(),2);m.train();m(torch.zeros((1,15165))).sum().backward()
 assert not m.backbone.training;assert all(p.grad is None for p in m.backbone.parameters());assert m.head.weight.grad is not None

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_downstream_head_inherits_backbone_device():
 m=FrozenBackbonePredictor(Toy().to("cuda:1" if torch.cuda.device_count()>1 else "cuda:0"),2)
 assert m.head.weight.device==m.backbone.p.device
 m(torch.zeros((1,15165),device=m.head.weight.device)).sum().backward()
 assert m.head.weight.grad is not None
