#!/usr/bin/env python3
"""List external input references without running a benchmark or downloading data."""
import argparse,ast,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_shared'))
from release_paths import external_asset,load_benchmark_json

def paths(node):
 if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='_external_asset' and node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):return node.args[0].value
 if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div) and isinstance(node.right,ast.Constant) and isinstance(node.right.value,str):
  left=paths(node.left)
  if left is not None:return left+'/'+node.right.value
 return None

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',required=True,choices=sorted(x.name for x in ROOT.iterdir() if x.is_dir() and not x.name.startswith('_')));p.add_argument('--script',help='Optional pipeline filename');p.add_argument('--require-present',action='store_true');a=p.parse_args()
 folder=ROOT/a.benchmark;found=set()
 for f in (folder/'pipeline').glob(a.script or '*.py'):
  t=ast.parse(f.read_text())
  for n in ast.walk(t):
   value=paths(n)
   if value is not None:found.add(value)
 def collect(x):
  if isinstance(x,dict):
   for v in x.values():collect(v)
  elif isinstance(x,list):
   for v in x:collect(v)
  elif isinstance(x,str) and x.startswith('external_assets/'):found.add(x.removeprefix('external_assets/'))
 if (folder/'config.json').exists():collect(json.loads((folder/'config.json').read_text()))
 rows=[{'resource':s,'resolved_path':str(external_asset(s)),'present':external_asset(s).exists()} for s in sorted(found)]
 print(json.dumps({'benchmark':a.benchmark,'scope':'Referenced resources including optional analyses; not a complete scientific input audit','resources':rows},indent=2))
 if a.require_present and any(not r['present'] for r in rows):raise SystemExit(1)
if __name__=='__main__':main()
