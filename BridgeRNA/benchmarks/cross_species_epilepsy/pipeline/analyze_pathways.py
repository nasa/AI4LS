#!/usr/bin/env python3
"""FDR-controlled GO/KEGG/Hallmark enrichment of frozen contextual rankings."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm, rankdata
def bh(p):
 p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def gmt(path):
 d={}
 for line in path.read_text().splitlines():
  z=line.rstrip().split('\t');d[z[0]]=set(map(str.upper,z[2:] if len(z)>2 else []))
 return d
def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark-root',type=Path,required=True);a=p.parse_args();b=a.benchmark_root;repo=b.parents[1];res=b/'results';x=pd.read_parquet(res/'contextual_gene_shift_metrics.parquet');root=repo/'benchmarks/_support/cross_species_exercise_response/results/per_study_ranked_gsea';libs={'GO':gmt(root/'GO_Biological_Process_2026.gmt'),'KEGG':gmt(root/'KEGG_2026.gmt')};hp=b/'references/hallmark_gene_sets.json'
 if hp.exists():libs['Hallmark']={k:set(map(str.upper,v)) for k,v in _load_benchmark_json(hp).items()}
 rows=[]
 for (layer,phase),q in x.groupby(['layer','mouse_phase']):
  q=q.set_index(q.gene.str.upper());universe=set(q.index);score=q.contextual_shift_cosine; ranks=rankdata(score);N=len(score)
  for lib,sets in libs.items():
   start=len(rows)
   for term,members in sets.items():
    m=q.index.isin(members);n=m.sum()
    if n<5 or n>2000:continue
    u=ranks[m].sum()-n*(n+1)/2;mu=n*(N-n)/2;sd=np.sqrt(n*(N-n)*(N+1)/12);z=(u-mu)/max(sd,1e-12)
    rows.append({'layer':layer,'mouse_phase':phase,'library':lib,'term':term,'genes_in_term':n,'mean_contextual_cosine':score[m].mean(),'rank_z':z,'conserved_rank_p':norm.sf(z),'divergent_rank_p':norm.cdf(z)})
   block=slice(start,len(rows));p1=[r['conserved_rank_p'] for r in rows[block]];p2=[r['divergent_rank_p'] for r in rows[block]]
   for r,q1,q2 in zip(rows[block],bh(p1),bh(p2)):r['conserved_rank_q']=q1;r['divergent_rank_q']=q2
 out=pd.DataFrame(rows);out.to_csv(res/'pathway_conservation_results.csv',index=False)
 # External validation is assessed only after results are frozen, by transparent keyword families.
 keys={'neuroinflammation':['INFLAM','IMMUNE','CYTOKINE','MICROGL','LEUKOCYTE'],'gliogenesis':['GLIA','GLIOGEN'],'synaptic':['SYNAP','NEUROTRANSM','AXON'],'neuronal':['NEURON','ION CHANNEL']};val=[]
 for label,terms in keys.items():
  z=out[out.term.str.upper().apply(lambda s:any(t in s for t in terms))]
  val.append({'published_theme':label,'matched_tested_terms':len(z),'significant_conserved_terms':int((z.conserved_rank_q<.05).sum()),'significant_divergent_terms':int((z.divergent_rank_q<.05).sum()),'best_conserved_q':z.conserved_rank_q.min() if len(z) else np.nan,'best_divergent_q':z.divergent_rank_q.min() if len(z) else np.nan})
 pd.DataFrame(val).to_csv(res/'published_external_validation_summary.csv',index=False)
 (res/'pathway_conservation_provenance.json').write_text(json.dumps({'test':'one-sided Mann-Whitney rank-sum normal approximation of per-gene contextual-shift cosine','multiple_testing':'BH separately by layer, mouse phase, library, and direction','universe':'15,165 Bridge vocabulary genes','term_size':'5-2000','libraries':list(libs),'external_validation':'post hoc lookup of frozen published themes; no tuning'},indent=2)+'\n');print(out.groupby(['layer','mouse_phase','library']).agg(conserved=('conserved_rank_q',lambda z:(z<.05).sum()),divergent=('divergent_rank_q',lambda z:(z<.05).sum())).to_string())
if __name__=='__main__':main()
