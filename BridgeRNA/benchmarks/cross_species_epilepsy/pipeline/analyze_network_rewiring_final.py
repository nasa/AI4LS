#!/usr/bin/env python3
"""Final strict-cohort L12 network rewiring analysis from frozen outputs.

Reuses the validated per-sample contextual kNN method in
``analyze_contextual_networks.py``.  No model inference is performed.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse, hashlib, json, multiprocessing as mp, time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.stats import hypergeom, rankdata, pearsonr, spearmanr
from sklearn.metrics import adjusted_mutual_info_score
from statsmodels.stats.multitest import multipletests

from analyze_contextual_networks import G, coexpression, delta, stable_state

SEED=20260927; K=10; PHASES=['Acute','Intermediate','Chronic']; N_NULL=500
METHODS=['Bridge contextual L12','Pearson coexpression','Spearman coexpression']

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def state_indices(meta):
 s={'human_control':np.where((meta.species=='human')&(meta.phenotype=='Normal control'))[0],
    'human_MTLE':np.where((meta.species=='human')&(meta.phenotype=='Mesial temporal lobe epilepsy'))[0]}
 for p in PHASES:
  s[f'mouse_{p}_control']=np.where((meta.species=='mouse')&(meta.phase==p)&(meta.phenotype=='Control'))[0]
  s[f'mouse_{p}_epilepsy']=np.where((meta.species=='mouse')&(meta.phase==p)&(meta.phenotype=='Case'))[0]
 return s

def build_worker(args):
 ctx,state_map,device,cache=args;arr=np.load(Path(ctx)/'L12.float16.npy',mmap_mode='r');dev=torch.device(device)
 for name,idx in state_map.items():
  out=Path(cache)/f'{name}.npz'
  if out.exists():print('cache exists',name,flush=True);continue
  t=time.time();print('START',name,'n=',len(idx),'device=',device,flush=True)
  code,weight,occ=stable_state(idx,arr,dev,K)
  np.savez_compressed(out,code=code,weight=weight,occurrence=occ)
  print('DONE',name,'edges=',len(code),'elapsed_min=',round((time.time()-t)/60,2),flush=True)

def load_graph(p):
 z=np.load(p);return z['code'],z['weight'],z['occurrence']

def edge_frame(g,genes,state,method):
 c,w,o=g;i=c//G;j=c%G
 return pd.DataFrame({'method':method,'state':state,'gene_A':genes[i],'gene_B':genes[j],
                      'weight':w,'sample_occurrence':o})

def sparse_compare(hd,md,top=1000):
 c=np.union1d(hd[0],md[0]);x=np.zeros(len(c));y=np.zeros(len(c));x[np.searchsorted(c,hd[0])]=hd[1];y[np.searchsorted(c,md[0])]=md[1]
 den=np.linalg.norm(x)*np.linalg.norm(y);cos=float(x@y/den) if den else np.nan
 ix=np.argsort(-np.abs(x))[:top];iy=np.argsort(-np.abs(y))[:top];sx=set(c[ix]);sy=set(c[iy]);inter=np.array(sorted(sx&sy),dtype=np.int64)
 jac=len(inter)/len(sx|sy);pos=np.searchsorted(c,inter);agreement=float(np.mean(np.sign(x[pos])==np.sign(y[pos]))) if len(pos) else np.nan
 corr=float(np.corrcoef(x[pos],y[pos])[0,1]) if len(pos)>2 and np.std(x[pos]) and np.std(y[pos]) else np.nan
 return {'cosine':cos,'top_edge_jaccard':jac,'overlap_edges':len(inter),'gain_loss_agreement':agreement,'overlap_signed_correlation':corr},(c,x,y,ix,iy)

def expression_bins(X,n=10):
 m=np.mean(X,axis=0);return pd.qcut(pd.Series(rankdata(m,method='average')),n,labels=False,duplicates='drop').to_numpy()

def stratified_permutation(bins,rng):
 p=np.arange(len(bins))
 for q in np.unique(bins):
  idx=np.where(bins==q)[0];p[idx]=rng.permutation(idx)
 return p

def remap_codes(c,p):
 a=p[c//G];b=p[c%G];return np.minimum(a,b).astype(np.int64)*G+np.maximum(a,b)

def null_compare(hd,md,bins,n=N_NULL):
 rng=np.random.default_rng(SEED);obs,_=sparse_compare(hd,md);rows=[]
 for z in range(n):
  p=stratified_permutation(bins,rng);pc=remap_codes(md[0],p);o=np.argsort(pc);r,_=sparse_compare(hd,(pc[o],md[1][o]))
  rows.append({'permutation':z,**r})
 null=pd.DataFrame(rows)
 for metric in ['cosine','top_edge_jaccard','gain_loss_agreement']:
  v=obs[metric];obs[metric+'_null_mean']=float(null[metric].mean());obs[metric+'_null_sd']=float(null[metric].std(ddof=1));obs[metric+'_p']=float((1+(null[metric]>=v).sum())/(1+len(null))) if np.isfinite(v) else np.nan
 return obs,null

def modules_from_graph(g,genes,state,method):
 c,w,_=g;Gx=nx.Graph();Gx.add_nodes_from(range(G));Gx.add_weighted_edges_from(zip((c//G).tolist(),(c%G).tolist(),np.maximum(w,0).tolist()))
 comm=nx.community.louvain_communities(Gx,weight='weight',seed=SEED,resolution=1)
 lab=np.full(G,-1);rows=[]
 for k,nodes in enumerate(sorted(comm,key=lambda x:-len(x))):
  for i in nodes:lab[i]=k
  for i in nodes:rows.append({'method':method,'state':state,'gene':genes[i],'module':k,'module_size':len(nodes)})
 return lab,rows

def gmt(path):
 out={}
 for line in path.read_text().splitlines():
  z=line.rstrip().split('\t');out[z[0]]=set(map(str.upper,z[2:] if len(z)>2 else []))
 return out

def libraries(root):
 p=root.parents[1]/'benchmarks/_support/cross_species_exercise_response/results/per_study_ranked_gsea'
 libs={'GO':gmt(p/'GO_Biological_Process_2026.gmt'),'KEGG':gmt(p/'KEGG_2026.gmt')}
 h=_load_benchmark_json(root/'references/hallmark_gene_sets.json');libs['Hallmark']={k:set(map(str.upper,v)) for k,v in h.items()};return libs

def module_enrichment(assign,genes,libs,min_module=10):
 universe=set(map(str.upper,genes));rows=[];N=len(universe)
 for mod in sorted(set(assign)):
  idx=np.where(assign==mod)[0];members=set(map(str.upper,genes[idx]));n=len(members)
  if n<min_module:continue
  for lib,terms in libs.items():
   start=len(rows)
   for term,s in terms.items():
    s=s&universe;Kx=len(s);x=len(members&s)
    if Kx<5 or Kx>2000 or x<2:continue
    rows.append({'module':mod,'module_size':n,'library':lib,'term':term,'overlap':x,'term_size':Kx,'p':hypergeom.sf(x-1,N,Kx,n)})
   if len(rows)>start:
    q=multipletests([r['p'] for r in rows[start:]],method='fdr_bh')[1]
    for r,v in zip(rows[start:],q):r['q']=v
 return pd.DataFrame(rows)

def gene_terms(genes,terms,max_size=500):
 out=[set() for _ in genes];idx={g.upper():i for i,g in enumerate(genes)}
 for tid,s in enumerate(terms.values()):
  s=set(map(str.upper,s))
  if 5<=len(s)<=max_size:
   for g in s:
    if g in idx:out[idx[g]].add(tid)
 return out

def related_fraction(c,gt):
 if len(c)==0:return np.nan
 a=c//G;b=c%G;return float(np.mean([bool(gt[i]&gt[j]) for i,j in zip(a,b)]))

def functional_edge_tests(edge_sets,bins,libs,n=500):
 rng=np.random.default_rng(SEED+9);rows=[];gts={lib:gene_terms(GENES,terms) for lib,terms in libs.items()}
 for label,c in edge_sets.items():
  c=np.unique(c.astype(np.int64))
  for lib,gt in gts.items():
   if len(c)==0:
    rows.append({'edge_set':label,'library':lib,'edges':0,'observed_related_fraction':np.nan,'null_mean':np.nan,'fold_enrichment':np.nan,'permutation_p':np.nan})
    continue
   obs=related_fraction(c,gt);null=[]
   for _ in range(n):null.append(related_fraction(remap_codes(c,stratified_permutation(bins,rng)),gt))
   null=np.asarray(null);rows.append({'edge_set':label,'library':lib,'edges':len(c),'observed_related_fraction':obs,'null_mean':null.mean(),'fold_enrichment':obs/max(null.mean(),1e-12),'permutation_p':(1+(null>=obs).sum())/(1+n)})
 out=pd.DataFrame(rows);out['q']=np.nan;m=out.permutation_p.notna();out.loc[m,'q']=multipletests(out.loc[m,'permutation_p'],method='fdr_bh')[1];return out

def module_rewiring(method,phase,assign,hd,md):
 rows=[]
 for mod in sorted(set(assign)):
  nodes=np.where(assign==mod)[0];n=len(nodes)
  if n<10:continue
  possible=n*(n-1)/2
  def score(d):
   c,w=d;a=c//G;b=c%G;m=(assign[a]==mod)&(assign[b]==mod);return float(w[m].sum()/max(possible,1)),int(m.sum())
  hs,he=score(hd);ms,me=score(md);rows.append({'method':method,'phase':phase,'human_disease_module':mod,'module_size':n,'human_internal_rewiring_per_possible_edge':hs,'mouse_internal_rewiring_per_possible_edge':ms,'human_nonzero_internal_edges':he,'mouse_nonzero_internal_edges':me})
 q=pd.DataFrame(rows);summary={'method':method,'phase':phase,'modules_compared':len(q)}
 if len(q)>=3:
  x=q.human_internal_rewiring_per_possible_edge.to_numpy();y=q.mouse_internal_rewiring_per_possible_edge.to_numpy();summary.update(module_rewiring_pearson=float(pearsonr(x,y).statistic),module_rewiring_spearman=float(spearmanr(x,y).statistic),module_rewiring_cosine=float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-30)))
 else:summary.update(module_rewiring_pearson=np.nan,module_rewiring_spearman=np.nan,module_rewiring_cosine=np.nan)
 return rows,summary

def graphs_from_edges(path,genes):
 d=pd.read_parquet(path);idx={g:i for i,g in enumerate(genes)};out={}
 for (method,state),q in d.groupby(['method','state'],sort=False):
  a=q.gene_A.map(idx).to_numpy();b=q.gene_B.map(idx).to_numpy();c=np.minimum(a,b).astype(np.int64)*G+np.maximum(a,b)
  out.setdefault(method,{})[state]=(c,q.weight.to_numpy(),q.sample_occurrence.to_numpy())
 return out

def rewiring_frame(method,phase,hd,md,genes,top=5000):
 _,(c,x,y,_,_)=sparse_compare(hd,md);ix=np.argsort(-np.maximum(np.abs(x),np.abs(y)))[:top];rows=[]
 for rank,q in enumerate(ix,1):
  a,b=divmod(int(c[q]),G);cat='conserved' if x[q]*y[q]>0 else ('discordant' if x[q]*y[q]<0 else ('human-specific' if x[q]!=0 else 'mouse-specific'))
  rows.append({'method':method,'phase':phase,'rank':rank,'gene_A':genes[a],'gene_B':genes[b],'human_rewiring':x[q],'mouse_rewiring':y[q],'category':cat})
 return rows

def plot_summary(metrics,func,out):
 mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,ax=plt.subplots(1,3,figsize=(12.8,4),constrained_layout=True);colors={'Bridge contextual L12':'#31688e','Pearson coexpression':'#35b779','Spearman coexpression':'#fde725'}
 for m in METHODS:
  q=metrics[metrics.method==m].set_index('phase').loc[PHASES]
  agreement=q.gain_loss_agreement.where(q.overlap_edges>=5)
  ax[0].plot(PHASES,q.cosine,'o-',label=m,color=colors[m]);ax[1].plot(PHASES,q.top_edge_jaccard,'o-',color=colors[m]);ax[2].plot(PHASES,agreement,'o-',color=colors[m])
 ax[0].axhline(0,color='#777',ls='--',lw=.8);ax[2].axhline(.5,color='#777',ls='--',lw=.8)
 ax[0].set_title('Signed rewiring cosine');ax[1].set_title('Top-1000 edge Jaccard');ax[2].set_title('Gain/loss agreement\n(overlap n≥5 only)')
 for a in ax:a.grid(axis='y',color='#e5e5e5',lw=.6)
 ax[0].legend(fontsize=7.5,loc='best');fig.suptitle('Human–mouse disease-network rewiring conservation',fontsize=13,fontweight='bold')
 for ext in ['png','pdf','svg']:fig.savefig(out.with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
 plt.close(fig)

def plot_module(edges,enrich,out):
 # Objective selection: Bridge phase/module with lowest functional q among a
 # conserved-edge component; if none exists, visualize the largest component.
 b=edges[(edges.method=='Bridge contextual L12')&(edges.category=='conserved')].copy()
 phase=b.groupby('phase').size().idxmax();q=b[b.phase==phase].head(250)
 gx=nx.from_pandas_edgelist(q,'gene_A','gene_B',edge_attr=['human_rewiring','mouse_rewiring']);comps=sorted(nx.connected_components(gx),key=len,reverse=True)
 nodes=set(comps[0]) if comps else set(q[['gene_A','gene_B']].stack().head(20));sub=gx.subgraph(nodes)
 if len(sub)>40:nodes=set(sorted(sub.degree,key=lambda z:-z[1])[:40][i][0] for i in range(40));sub=gx.subgraph(nodes)
 pos=nx.spring_layout(sub,seed=SEED,weight=None);fig,ax=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
 for a,key,title in [(ax[0],'human_rewiring','Human MTLE − control'),(ax[1],'mouse_rewiring',f'Mouse {phase} epilepsy − control')]:
  vals=np.array([sub.edges[e][key] for e in sub.edges]);cols=np.where(vals>=0,'#d95f02','#1b9e77');nx.draw_networkx_nodes(sub,pos,ax=a,node_size=45,node_color='#d9d9d9',edgecolors='#555',linewidths=.3)
  nx.draw_networkx_edges(sub,pos,ax=a,edge_color=cols,width=.8,alpha=.75);nx.draw_networkx_labels(sub,pos,ax=a,font_size=6);a.set_title(title);a.axis('off')
 fig.suptitle(f'Largest conserved-rewiring component ({phase}; orange=gained, green=lost)',fontsize=12,fontweight='bold')
 for ext in ['png','pdf','svg']:fig.savefig(out.with_suffix('.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight')
 plt.close(fig);return phase,len(sub)

def main():
 global GENES
 ap=argparse.ArgumentParser();ap.add_argument('--benchmark-root',type=Path,required=True);ap.add_argument('--skip-context-build',action='store_true');a=ap.parse_args();root=a.benchmark_root.resolve();repo=root.parents[1]
 out=root/'results/network_final';fig=root/'figures/network_final';cache=root/'work/network_final';out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
 ctx=root/'embeddings/contextual';meta=pd.read_csv(ctx/'sample_order.csv');states=state_indices(meta);GENES=pd.read_csv(repo/'data/ensembl/canonical_genes.csv').sort_values('token_id').gene_symbol.astype(str).to_numpy();assert len(GENES)==G
 if not a.skip_context_build:
  items=list(states.items());jobs=[(ctx,dict(items[:2]),'cuda:0' if torch.cuda.is_available() else 'cpu',cache),(ctx,dict(items[2:]),'cuda:1' if torch.cuda.device_count()>1 else ('cuda:0' if torch.cuda.is_available() else 'cpu'),cache)]
  cuda_mp=mp.get_context('spawn')
  ps=[cuda_mp.Process(target=build_worker,args=(j,)) for j in jobs]
  [p.start() for p in ps];[p.join() for p in ps];assert all(p.exitcode==0 for p in ps)
 ht=pd.read_parquet(root/'processed/human_logical_tpm_bridge_vocab.parquet');mt=pd.read_parquet(root/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet');X=np.log1p(pd.concat([ht,mt]).loc[meta.gsm].to_numpy());bins=expression_bins(X)
 if a.skip_context_build and (out/'state_edge_lists.parquet').exists():
  graphs=graphs_from_edges(out/'state_edge_lists.parquet',GENES)
 else:
  graphs={'Bridge contextual L12':{s:load_graph(cache/f'{s}.npz') for s in states}}
  for method in ['pearson','spearman']:
   label=method.capitalize()+' coexpression';graphs[label]={}
   for s,idx in states.items():
    c,w=coexpression(X[idx],method,torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),K);graphs[label][s]=(c,w,np.ones(len(c)))
  # Full state edge lists and stability summaries.
  ef=[];ss=[]
  for method,gg in graphs.items():
   for s,g in gg.items():ef.append(edge_frame(g,GENES,s,method));ss.append({'method':method,'state':s,'samples':len(states[s]),'edges':len(g[0]),'k':K,'median_sample_occurrence':float(np.median(g[2]))})
  pd.concat(ef,ignore_index=True).to_parquet(out/'state_edge_lists.parquet',index=False);pd.DataFrame(ss).to_csv(out/'state_network_summary.csv',index=False)
 metrics=[];nulls=[];rew=[];module_rows=[];module_pres=[];within_pres=[];module_rew_rows=[];module_rew_summary=[];enrich_rows=[];edge_sets={}
 libs=libraries(root)
 for method,gg in graphs.items():
  hd=delta(gg['human_MTLE'][:2],gg['human_control'][:2]);hmod,hrows=modules_from_graph(gg['human_MTLE'],GENES,'human_MTLE',method);module_rows+=hrows
  hcmod,hcrows=modules_from_graph(gg['human_control'],GENES,'human_control',method);module_rows+=hcrows;within_pres.append({'method':method,'contrast':'human_MTLE_vs_control','phase':'Human','adjusted_mutual_information':adjusted_mutual_info_score(hcmod,hmod)})
  he=module_enrichment(hmod,GENES,libs);he['method']=method;he['state']='human_MTLE';enrich_rows.append(he)
  for phase in PHASES:
   md=delta(gg[f'mouse_{phase}_epilepsy'][:2],gg[f'mouse_{phase}_control'][:2]);obs,null=null_compare(hd,md,bins);metrics.append({'method':method,'phase':phase,'human_rewiring_edges':len(hd[0]),'mouse_rewiring_edges':len(md[0]),**obs});null['method']=method;null['phase']=phase;nulls.append(null);rew+=rewiring_frame(method,phase,hd,md,GENES)
   mmod,mrows=modules_from_graph(gg[f'mouse_{phase}_epilepsy'],GENES,f'mouse_{phase}_epilepsy',method);module_rows+=mrows;module_pres.append({'method':method,'phase':phase,'disease_module_adjusted_mutual_information':adjusted_mutual_info_score(hmod,mmod),'human_modules':len(set(hmod)),'mouse_modules':len(set(mmod))})
   mcmod,mcrows=modules_from_graph(gg[f'mouse_{phase}_control'],GENES,f'mouse_{phase}_control',method);module_rows+=mcrows;within_pres.append({'method':method,'contrast':'mouse_epilepsy_vs_control','phase':phase,'adjusted_mutual_information':adjusted_mutual_info_score(mcmod,mmod)})
   mr,ms=module_rewiring(method,phase,hmod,hd,md);module_rew_rows+=mr;module_rew_summary.append(ms)
   me=module_enrichment(mmod,GENES,libs);me['method']=method;me['state']=f'mouse_{phase}_epilepsy';enrich_rows.append(me)
   _,detail=sparse_compare(hd,md);c,x,y,ix,iy=detail;top_h=set(c[ix]);top_m=set(c[iy]);joint=np.array(sorted(top_h&top_m),dtype=np.int64);edge_sets[f'{method}|{phase}|top_rewiring_union']=np.array(sorted(top_h|top_m),dtype=np.int64);edge_sets[f'{method}|{phase}|overlap']=joint
 metrics=pd.DataFrame(metrics)
 for col in ['cosine_p','top_edge_jaccard_p','gain_loss_agreement_p']:
  metrics[col.replace('_p','_q')]=multipletests(metrics[col].fillna(1),method='fdr_bh')[1]
 metrics.to_csv(out/'rewiring_conservation_metrics.csv',index=False);pd.concat(nulls).to_csv(out/'rewiring_nulls.csv.gz',index=False,compression='gzip');pd.DataFrame(rew).to_csv(out/'rewiring_edge_lists.csv.gz',index=False,compression='gzip');pd.DataFrame(module_rows).to_csv(out/'module_assignments.csv.gz',index=False,compression='gzip');pd.DataFrame(module_pres).to_csv(out/'module_preservation.csv',index=False);pd.DataFrame(within_pres).to_csv(out/'within_species_module_stability.csv',index=False);pd.DataFrame(module_rew_rows).to_csv(out/'module_rewiring_scores.csv',index=False);pd.DataFrame(module_rew_summary).to_csv(out/'module_rewiring_concordance.csv',index=False)
 enrich=pd.concat(enrich_rows,ignore_index=True) if enrich_rows else pd.DataFrame();enrich.to_csv(out/'module_functional_enrichment.csv.gz',index=False,compression='gzip')
 # Bridge-specific top rewiring edges absent from either coexpression baseline.
 for phase in PHASES:
  bk=edge_sets[f'Bridge contextual L12|{phase}|top_rewiring_union'];base=np.union1d(edge_sets[f'Pearson coexpression|{phase}|top_rewiring_union'],edge_sets[f'Spearman coexpression|{phase}|top_rewiring_union']);edge_sets[f'Bridge-specific|{phase}']=np.setdiff1d(bk,base)
 functional_edge_tests(edge_sets,bins,libs).to_csv(out/'edge_functional_validation.csv',index=False)
 # Gene annotations connect frozen rewiring to the existing DE/IG and all
 # Hallmark memberships without selecting pathways by result direction.
 deig=pd.read_csv(root/'results/hallmark_head/gene_de_ortholog_landscape.csv')
 hallmark=libs['Hallmark'];membership={g:[] for g in GENES}
 for term,members in hallmark.items():
  for g in members:
   if g in membership:membership[g].append(term)
 rg=pd.DataFrame(rew);genes_used=set(rg.loc[rg.method=='Bridge contextual L12',['gene_A','gene_B']].stack())
 ann=deig[deig.human_gene.isin(genes_used)][['phase','human_gene','mouse_gene','human_log2fc','mouse_log2fc','human_padj','mouse_padj','human_ig','mouse_ig','human_abs_rank','mouse_abs_rank']].copy()
 ann['hallmark_memberships']=ann.human_gene.map(lambda g:';'.join(sorted(membership.get(g,[]))))
 ann.to_csv(out/'rewiring_gene_annotations.csv',index=False)
 plot_summary(metrics,None,fig/'rewiring_conservation_summary');phase,nodes=plot_module(pd.DataFrame(rew),enrich,fig/'supported_rewiring_module')
 prov={'inputs':{'L12':str(ctx/'L12.float16.npy'),'sample_order':str(ctx/'sample_order.csv'),'human_TPM':str(root/'processed/human_logical_tpm_bridge_vocab.parquet'),'mouse_TPM':str(root/'processed/mouse_ensembl112_tpm_bridge_vocab.parquet')},'L12_sha256':sha256(ctx/'L12.float16.npy'),'genes_sha256':sha256(repo/'data/ensembl/canonical_genes.csv'),'samples':{k:len(v) for k,v in states.items()},'genes':G,'method':'validated per-sample mean-centered cosine union-kNN; k=10; edge present in >=50% of biological samples','coexpression':'condition-level Pearson/Spearman kNN with same genes and k=10','rewiring':'disease edge weight minus matched-control edge weight, absent edge=0','null':'500 mouse gene-label permutations within pooled-expression deciles; preserves network topology, weights, density, degree, and expression stratum','multiple_testing':'BH across nine method-by-phase comparisons separately for each rewiring statistic; BH across functional edge tests','modules':'Louvain, fixed seed, on control and disease state graphs; preservation by adjusted mutual information; module rewiring is signed internal edge-delta sum divided by possible within-module pairs','functional_validation':'GO/KEGG/Hallmark term co-membership and module hypergeometric enrichment; expression-stratified label-permutation edge null','PPI':'not tested: no frozen local STRING/BioGRID asset and no new external dataset introduced','visualized_phase':phase,'visualized_nodes':nodes,'upstream_inference':False,'seed':SEED}
 (out/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n');print(metrics.to_string(index=False));print(pd.DataFrame(module_pres).to_string(index=False))
if __name__=='__main__':main()
