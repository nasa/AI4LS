"""Optional full-vocabulary checks against a local development reference.

Set BRIDGERNA_REFERENCE_SOURCE and BRIDGERNA_BUNDLE to run. No external paths or
weights are bundled. Synthetic inputs verify compatibility, not biology.
"""
import ast,json,os,sys
from pathlib import Path
import numpy as np,pytest,torch
S=os.environ.get('BRIDGERNA_REFERENCE_SOURCE');H=os.environ.get('BRIDGERNA_BUNDLE')
pytestmark=pytest.mark.skipif(not S or not H,reason='Set local reference source and weight bundle to run full checkpoint parity')

@pytest.mark.parametrize('masked',[False,True])
def test_full_checkpoint_parity(masked):
 from bridgerna import from_pretrained,predict,extract_embeddings
 source=Path(S);sys.path.insert(0,str(source/'src'))
 try:
  from fm_embed.model import load_expression_performer
  device=os.environ.get('BRIDGERNA_TEST_DEVICE','cpu')
  original,_=load_expression_performer(source/'model/r7hnr92k/best_model.pt',source/'model/r7hnr92k/config.json',15165,device=device)
  model=from_pretrained(H,device=device)
  for k,v in original.state_dict().items():assert torch.equal(v,model.state_dict()[k])
  # Isolate original training classes without importing legacy data/cluster code.
  tree=ast.parse((source/'training/training scripts/train_flash.py').read_text())
  nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['RotaryExpressionEmbedding','FlashTransformerLayer','ExpressionPerformer']]
  ns={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}
  exec(compile(ast.Module(body=nodes,type_ignores=[]),'reference_training_classes','exec'),ns)
  ref=ns['ExpressionPerformer'](15165,hidden_dim=512,n_heads=8,n_layers=12,ffn_dim=2048,ree_base=100,mask_token_id=-10,feature_type='flash',compute_type='iter',include_species_embedding=False,num_species=2).to(device).eval();ref.load_state_dict(model.state_dict(),strict=True)
  rng=np.random.default_rng(42);x=np.log1p(rng.lognormal(0,1,(1,15165))).astype(np.float32)
  if masked:x[:,rng.choice(15165,2274,replace=False)]=-10
  t=torch.as_tensor(x,device=device)
  with torch.inference_mode():
   pred=original(t).cpu().numpy();z=original.encode(t).cpu().numpy();training=ref(t).cpu().numpy()
  assert np.allclose(pred,predict(model,x),rtol=1e-5,atol=1e-6)
  assert np.allclose(z,extract_embeddings(model,x),rtol=1e-5,atol=1e-6)
  assert np.allclose(training,pred,rtol=1e-5,atol=1e-6)
 finally:sys.path.remove(str(source/'src'))
