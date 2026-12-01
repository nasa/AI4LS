#!/usr/bin/env python3
"""Execute cached benchmark reports without training, inference or downloads."""
import argparse,json,os,time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__)
 names=sorted(x.name for x in ROOT.iterdir() if x.is_dir() and not x.name.startswith('_'))
 p.add_argument('--benchmark',nargs='+',choices=names,help='Default: every included benchmark')
 p.add_argument('--kernel',default='python3');p.add_argument('--timeout',type=int,default=600);p.add_argument('--status-dir',type=Path)
 a=p.parse_args();selected=a.benchmark or names;records=[]
 for i,name in enumerate(selected,1):
  start=time.monotonic();folder=ROOT/name;path=folder/f'{name}.ipynb'
  print(f'[{i}/{len(selected)}] Executing {name} from cached results',flush=True)
  try:
   n=nbformat.read(path,as_version=4)
   NotebookClient(n,timeout=a.timeout,kernel_name=a.kernel,resources={'metadata':{'path':str(folder)}}).execute(env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
   assert not [o for c in n.cells for o in c.get('outputs',[]) if o.output_type=='error']
   n.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
   nbformat.write(n,path)
   record={'benchmark':name,'status':'passed','code_cells':sum(c.cell_type=='code' for c in n.cells),'elapsed_seconds':time.monotonic()-start,'mode':'cached evidence only'}
  except Exception as e:
   record={'benchmark':name,'status':'failed','error':str(e),'elapsed_seconds':time.monotonic()-start}
   print(f'{name}: {type(e).__name__}: {str(e)[-1200:]}',flush=True)
  records.append(record)
  if a.status_dir:
   a.status_dir.mkdir(parents=True,exist_ok=True);(a.status_dir/'report_execution.json').write_text(json.dumps(records,indent=2)+'\n')
  print(f'{name}: {record["status"]} ({record["elapsed_seconds"]:.1f}s)',flush=True)
 if any(r['status']!='passed' for r in records):raise SystemExit(1)
if __name__=='__main__':main()
