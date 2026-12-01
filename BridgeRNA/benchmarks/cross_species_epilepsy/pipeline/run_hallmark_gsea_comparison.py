#!/usr/bin/env python3
"""Conventional preranked Hallmark GSEA baseline and frozen-evidence comparison."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import gseapy as gp
from scipy.stats import pearsonr, spearmanr

PHASES=["Acute","Intermediate","Chronic"]

def cosine(a,b): return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))

def parse_gmt(path):
    ans={}
    for line in Path(path).read_text().splitlines():
        p=line.rstrip().split("\t"); ans[p[0]]=[x.upper() for x in p[2:]]
    return ans

def classify(qpos,qneg,z):
    if qpos<.05 and z>0:return "conserved"
    if qneg<.05 and z<0:return "divergent"
    return "no evidence"

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark-root",type=Path,required=True)
    ap.add_argument("--hallmark-root",type=Path,required=True);ap.add_argument("--permutations",type=int,default=5000)
    a=ap.parse_args();b=a.benchmark_root;out=b/"results/hallmark_head";out.mkdir(parents=True,exist_ok=True)
    probe=np.load(a.hallmark_root/"results/frozen_gtex_hallmark_probe.npz",allow_pickle=True)
    hallmarks=probe["hallmarks"].astype(str).tolist()
    manifest=_load_benchmark_json(a.hallmark_root/"results/frozen_pathway_system_manifest.json")
    gmt=Path(manifest.get("hallmark_gmt","external_assets"))
    if not gmt.exists(): gmt=_external_asset('unresolved/Enrichr.MSigDB_Hallmark_2020.gmt')
    sets=parse_gmt(gmt); assert set(sets)==set(hallmarks) and len(sets)==50
    de=pd.read_csv(b/"results/exposure_extension/de_signature_gene_effects.csv")
    tables=[]
    contrasts=[("human","all")]+[("mouse",p) for p in PHASES]
    for species,phase in contrasts:
        d=de[(de.species==species)&(de.phase==phase)][["gene","log2FoldChange"]].dropna()
        d["gene"]=d.gene.astype(str).str.upper();d=d.groupby("gene",as_index=False).log2FoldChange.mean().sort_values("log2FoldChange",ascending=False)
        pre=gp.prerank(rnk=d,gene_sets=sets,permutation_num=a.permutations,min_size=5,max_size=1000,
                       seed=20260924,threads=1,verbose=False,outdir=None)
        r=pre.res2d.rename(columns={"Term":"hallmark","ES":"es","NES":"nes","NOM p-val":"nominal_p","FDR q-val":"fdr_q"})
        r["species"]=species;r["phase"]=phase
        tables.append(r[["species","phase","hallmark","es","nes","nominal_p","fdr_q","Lead_genes","Tag %","Gene %"]])
    gsea=pd.concat(tables,ignore_index=True);gsea.to_csv(out/"conventional_hallmark_gsea.csv",index=False)
    h=gsea.query("species=='human'").set_index("hallmark").loc[hallmarks]
    rows=[]
    for phase in PHASES:
        m=gsea.query("species=='mouse' and phase==@phase").set_index("hallmark").loc[hallmarks]
        a1=h.nes.to_numpy(float);a2=m.nes.to_numpy(float)
        rows.append(dict(phase=phase,pearson=pearsonr(a1,a2).statistic,spearman=spearmanr(a1,a2).statistic,
                         cosine=cosine(a1,a2),both_fdr_significant_same_direction=int(((h.fdr_q<.05)&(m.fdr_q<.05)&(np.sign(h.nes)==np.sign(m.nes))).sum()),
                         both_fdr_significant_opposite_direction=int(((h.fdr_q<.05)&(m.fdr_q<.05)&(np.sign(h.nes)!=np.sign(m.nes))).sum())))
    pd.DataFrame(rows).to_csv(out/"conventional_hallmark_gsea_correspondence.csv",index=False)
    # Frozen-evidence comparison: exact Hallmark terms only, no new pathway search.
    head=pd.read_csv(out/"strict_individual_hallmarks.csv")
    ctx=pd.read_csv(b/"results/pathway_conservation_results.csv").query("layer=='L12' and library=='Hallmark'")
    ig=pd.read_csv(b/"results/exposure_extension/ig_pathway_conservation.csv").query("analysis=='conserved_ig' and library=='Hallmark'")
    kim_path=b/"results/kim_external_validation/kim_to_bridge_term_mapping.csv"
    kim=pd.read_csv(kim_path) if kim_path.exists() else pd.DataFrame()
    rows=[]
    for phase in PHASES:
        mh=gsea.query("species=='mouse' and phase==@phase").set_index("hallmark")
        hh=gsea.query("species=='human'").set_index("hallmark")
        for term in hallmarks:
            q=head[(head.phase==phase)&(head.hallmark==term)].iloc[0]
            c=ctx[(ctx.mouse_phase==phase)&(ctx.term==term)]
            i=ig[(ig.mouse_phase==phase)&(ig.term==term)]
            ccat="not available" if c.empty else classify(float(c.conserved_rank_q.iloc[0]),float(c.divergent_rank_q.iloc[0]),float(c.rank_z.iloc[0]))
            icat="not available" if i.empty else classify(float(i.positive_q.iloc[0]),float(i.negative_q.iloc[0]),float(i.rank_z.iloc[0]))
            gh,gm=hh.loc[term],mh.loc[term]
            if gh.fdr_q<.05 and gm.fdr_q<.05: gcat="concordant" if np.sign(gh.nes)==np.sign(gm.nes) else "discordant"
            else:gcat="no joint FDR evidence"
            mapped=False
            if not kim.empty:
                namecol=next((x for x in ["bridge_term_name","Bridge term name","bridge_term"] if x in kim.columns),None)
                mapped=bool(namecol and kim[namecol].astype(str).eq(term).any())
            rows.append(dict(phase=phase,hallmark=term,head_classification=q.classification,
                head_human_delta=q.human_delta,head_mouse_delta=q.mouse_delta,head_conserved_q=q.conserved_q,head_discordant_q=q.discordant_q,
                gsea_human_nes=gh.nes,gsea_human_q=gh.fdr_q,gsea_mouse_nes=gm.nes,gsea_mouse_q=gm.fdr_q,gsea_classification=gcat,
                contextual_l12_classification=ccat,contextual_rank_z=np.nan if c.empty else c.rank_z.iloc[0],
                contextual_best_q=np.nan if c.empty else min(c.conserved_rank_q.iloc[0],c.divergent_rank_q.iloc[0]),
                ig_classification=icat,ig_rank_z=np.nan if i.empty else i.rank_z.iloc[0],
                ig_best_q=np.nan if i.empty else min(i.positive_q.iloc[0],i.negative_q.iloc[0]),kim_premapped_term=mapped))
    comp=pd.DataFrame(rows);comp.to_csv(out/"frozen_evidence_comparison.csv",index=False)
    (out/"gsea_provenance.json").write_text(json.dumps({"method":"gseapy.prerank","version":gp.__version__,"ranking":"existing strict-cohort DESeq2 log2FoldChange",
        "gene_sets":str(gmt),"all_50_hallmarks_tested":True,"permutations":a.permutations,"seed":20260924,
        "same_samples":"GSE256068 10 control/58 MTLE; GSE319769 phase-specific 6 control/6 kainate",
        "note":"GSEA is a conventional gene-level DE baseline, not an independent sample-label permutation test of the 50-D head vector."},indent=2)+"\n")
    print(pd.DataFrame(rows).groupby(["phase","head_classification"]).size())
    print(pd.read_csv(out/"conventional_hallmark_gsea_correspondence.csv").to_string(index=False))
if __name__=="__main__":main()
