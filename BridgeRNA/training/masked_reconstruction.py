"""Minimal portable continued-training recipe using the existing reconstruction objective.

Not the original distributed pretraining infrastructure. Supply independent
study-split train/validation matrices; this script does not launch automatically.
"""
import argparse,json,random
from pathlib import Path
import numpy as np,torch
from bridgerna import from_pretrained,vocabulary

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--train-groups',required=True);p.add_argument('--validation-groups',required=True);p.add_argument('--genes',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int,default=1);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 assert json.loads(Path(a.genes).read_text())==vocabulary()
 tr=np.load(a.train,allow_pickle=False);va=np.load(a.validation,allow_pickle=False)
 tg=json.loads(Path(a.train_groups).read_text());vg=json.loads(Path(a.validation_groups).read_text())
 assert len(tg)==len(tr) and len(vg)==len(va) and not set(tg)&set(vg)
 for x in [tr,va]:assert len(x)>0 and x.shape[1]==15165 and np.isfinite(x).all() and (x>=0).all()
 if a.epochs<1:raise ValueError('epochs must be positive')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('Use a new empty output directory')
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 model=from_pretrained(a.bundle,device=a.device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0)
 def loss_for(x,rng):
  truth=torch.as_tensor(x[None],dtype=torch.float32,device=a.device);mask=rng.choice(15165,max(1,int(15165*.15)),replace=False);masked=truth.clone();masked[:,mask]=-10
  return torch.nn.functional.mse_loss(model(masked)[:,mask],truth[:,mask])
 best=float('inf');records=[]
 for epoch in range(a.epochs):
  model.train();rng=np.random.default_rng(a.seed+epoch);losses=[]
  for i,idx in enumerate(rng.permutation(len(tr))):
   opt.zero_grad();loss=loss_for(tr[idx],rng);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
   if i%10==0:print(f'epoch={epoch+1} train={i+1}/{len(tr)}',flush=True)
  model.eval();vrng=np.random.default_rng(a.seed)
  with torch.no_grad():v=float(np.mean([float(loss_for(x,vrng)) for x in va]))
  records.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=v))
  if v<best:best=v;torch.save({'model_state_dict':model.state_dict()},out/'model.pt')
  (out/'run.json').write_text(json.dumps({'seed':a.seed,'split_groups_disjoint':True,'protocol':'continued training, 15% random masked-position MSE; batch size 1; no AMP/scheduler; not original pretraining reproduction','epochs':records},indent=2)+'\n')
if __name__=='__main__':main()
