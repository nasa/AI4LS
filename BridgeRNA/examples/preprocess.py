"""Prepare a samples×genes CSV and save a matrix plus exact gene/sample order."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from bridgerna import prepare_expression,vocabulary
p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--species',choices=['human','mouse'],required=True);p.add_argument('--input-type',choices=['counts','tpm','log1p_tpm'],required=True);p.add_argument('--gene-id-type',choices=['symbol','ensembl'],default='symbol');p.add_argument('--output',required=True)
a=p.parse_args();frame=pd.read_csv(a.csv,index_col=0)
x,audit=prepare_expression(frame,species=a.species,input_type=a.input_type,gene_id_type=a.gene_id_type)
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.save(out,x)
out.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2)+'\n')
out.with_suffix('.genes.json').write_text(json.dumps(vocabulary())+'\n')
out.with_suffix('.samples.json').write_text(json.dumps(frame.index.astype(str).tolist())+'\n')
