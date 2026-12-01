#!/usr/bin/env python3
"""Prepare annotation-matched TPM for eligible seen MTLE extension studies."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse, hashlib, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

from prepare_primary_inputs import counts_to_tpm, gtf_exon_union


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("--repo-root",type=Path,required=True);p.add_argument("--benchmark-root",type=Path,required=True);a=p.parse_args()
    b=a.benchmark_root; w=b/"work/exposure_extension"; out=b/"results/exposure_extension"; proc=w/"processed"
    out.mkdir(parents=True,exist_ok=True);proc.mkdir(parents=True,exist_ok=True)
    canonical=pd.read_csv(a.repo_root/"data/ensembl/canonical_genes.csv").gene_symbol.astype(str).tolist()
    ortho=pd.read_csv(a.repo_root/"data/ensembl/orthologs_one2one.txt",sep="\t")
    manifest=pd.read_csv(b/"results/sample_manifest.csv"); exposure=pd.read_csv(b/"results/pretraining_exposure_manifest.csv")
    audit=[]

    # GSE186334: deposited integer HTSeq counts, Ensembl release 71 / GRCh37.
    hgtf=w/"annotation/Homo_sapiens.GRCh37.71.gtf.gz"; hl=gtf_exon_union(hgtf)
    hid=(hl.assign(gene_id=hl.gene_id.str.split(";"))).explode("gene_id").drop_duplicates("gene_id").set_index("gene_id")
    hp=w/"source/GSE186334_Hip_cyt_CTLvsW0_countTable_edgeR.txt.gz"
    hc=pd.read_csv(hp,sep="\t",index_col=0)
    guide=pd.read_csv(w/"source/GSE186334_guide_Hip_cyt_CTLvsW0.txt.gz",sep=r"\s+",header=None,names=["sample","condition"])
    sample_names=guide["sample"].str.replace(".counts","",regex=False).tolist(); hc.columns=sample_names
    htpm=counts_to_tpm(hc,hid.exon_length)
    hs=manifest.query("gse == 'GSE186334' and benchmark_eligible").copy()
    title={
      "GSM5643946":"Hip_cyt_C02-05","GSM5643947":"Hip_cyt_C04-05","GSM5643948":"Hip_cyt_C05-93",
      "GSM5643952":"Hip_cyt_E05-35","GSM5643953":"Hip_cyt_E05-33","GSM5643954":"Hip_cyt_E13-12","GSM5643955":"Hip_cyt_E14-07"}
    # Map the cytoplasmic GSM in each biological unit; nuclear aliquots remain provenance only.
    hs["cyt_gsm"]=hs.gsm.str.split(";").str[0];hs["matrix_column"]=hs.cyt_gsm.map(title)
    he=exposure.query("gse == 'GSE186334'")[["benchmark_sample_id","exposure_category"]]
    hs=hs.merge(he,left_on="biological_unit_id",right_on="benchmark_sample_id",validate="one_to_one")
    hsymbol=hid.gene_symbol.reindex(htpm.index)
    hcollapsed=htpm.assign(gene_symbol=hsymbol.to_numpy()).dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    hbridge=hcollapsed.reindex(canonical,fill_value=0).T.loc[hs.matrix_column].astype("float32")
    hbridge.index=hs.biological_unit_id.to_numpy(); hbridge.to_parquet(proc/"GSE186334_bridge_tpm.parquet")
    hc.to_csv(proc/"GSE186334_integer_counts.csv.gz")
    hs.assign(input_study="GSE186334",input_annotation="Ensembl 71 GRCh37",input_fraction="hippocampus cytoplasm").to_csv(out/"GSE186334_input_manifest.csv",index=False)
    audit.append({"species":"human","study":"GSE186334","samples":len(hs),"source_genes":len(hc),"valid_length_genes":len(htpm),"bridge_genes_nonzero":int((hbridge.sum()>0).sum()),"tpm_method":"deposited HTSeq counts / Ensembl-71 exon-union length","annotation_sha256":sha(hgtf),"exact_seen":int((hs.exposure_category=="exact-sample seen").sum()),"study_seen_sample_unseen":int((hs.exposure_category=="study-seen / sample-unseen").sum())})

    # GSE99577: 144 deposited integer per-GSM count files, Ensembl release 81 / GRCm38.
    mgtf=w/"annotation/Mus_musculus.GRCm38.81.gtf.gz"; ml=gtf_exon_union(mgtf)
    mid=(ml.assign(gene_id=ml.gene_id.str.split(";"))).explode("gene_id").drop_duplicates("gene_id").set_index("gene_id")
    tar_path=w/"source/GSE99577_RAW.tar"; frames={}
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            gsm=Path(member.name).name.split("_")[0]
            with archive.extractfile(member) as raw:
                z=pd.read_csv(raw,sep="\t",compression="gzip",index_col=0)
            frames[gsm]=z.iloc[:,0]
    mc=pd.DataFrame(frames); mtpm=counts_to_tpm(mc,mid.exon_length)
    mmap=ortho.query("`Human homology type` == 'ortholog_one2one' and `Human orthology confidence [0 low, 1 high]` == 1").drop_duplicates("Gene stable ID").set_index("Gene stable ID")["Human gene name"]
    mcollapsed=mtpm.assign(gene_symbol=mmap.reindex(mtpm.index).to_numpy()).dropna(subset=["gene_symbol"]).groupby("gene_symbol").sum()
    ms=manifest.query("gse == 'GSE99577' and benchmark_eligible").copy()
    me=exposure.query("gse == 'GSE99577'")[["sra_run","exposure_category"]]
    ms=ms.merge(me,on="sra_run",validate="one_to_one")
    mbridge=mcollapsed.reindex(canonical,fill_value=0).T.loc[ms.gsm].astype("float32");mbridge.to_parquet(proc/"GSE99577_bridge_tpm.parquet")
    mc.to_csv(proc/"GSE99577_integer_counts.csv.gz")
    ms.assign(input_study="GSE99577",input_annotation="Ensembl 81 GRCm38").to_csv(out/"GSE99577_input_manifest.csv",index=False)
    audit.append({"species":"mouse","study":"GSE99577","samples":len(ms),"source_genes":len(mc),"valid_length_genes":len(mtpm),"bridge_genes_nonzero":int((mbridge.sum()>0).sum()),"tpm_method":"deposited counts / Ensembl-81 exon-union length","annotation_sha256":sha(mgtf),"exact_seen":int((ms.exposure_category=="exact-sample seen").sum()),"study_seen_sample_unseen":int((ms.exposure_category=="study-seen / sample-unseen").sum())})
    pd.DataFrame(audit).to_csv(out/"exposure_input_audit.csv",index=False)
    (out/"exposure_input_provenance.json").write_text(json.dumps({"studies":["GSE186334","GSE99577"],"tpm_denominator":"all deposited count genes having a positive annotation-matched exon-union length, before Bridge subsetting","cross_species_alignment":"none","limitations":["GSE186334 uses the cytoplasmic aliquot of each retained biological unit; nuclear aliquots are not pooled","other inventoried studies were not admitted without a validated count/TPM and annotation combination"]},indent=2)+"\n")
    print(pd.DataFrame(audit).to_string(index=False))
if __name__=="__main__":main()
