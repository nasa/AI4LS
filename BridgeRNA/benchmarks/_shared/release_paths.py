"""Resolve benchmark code and separately supplied resources."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path(os.environ.get("BRIDGERNA_BENCHMARK_ASSETS", ROOT/"work/benchmark_assets")).expanduser().resolve()
BUNDLE=Path(os.environ["BRIDGERNA_MODEL_BUNDLE"]).expanduser().resolve() if os.environ.get("BRIDGERNA_MODEL_BUNDLE") else None

def external_asset(relative):
    relative=str(relative).removeprefix("external_assets/")
    candidate=ASSETS/relative
    if candidate.exists():return candidate
    resources=ROOT/"bridgerna/data/resources"
    aliases={"data/ensembl/canonical_genes.csv":"canonical_genes.csv","data/archs4/train_orthologs/canonical_genes.csv":"canonical_genes.csv","data/ensembl/orthologs_one2one.txt":"orthologs_one2one.tsv","data/gencode/gencode_v49_gene_exon_lengths.csv":"human_gene_exon_lengths.csv","data/gencode/gencode_v49_mouse_gene_exon_lengths.csv":"mouse_gene_exon_lengths.csv"}
    if relative in aliases:return resources/aliases[relative]
    if BUNDLE:
        if relative=="model/r7hnr92k/best_model.pt":return BUNDLE/"model.pt"
        if relative=="model/r7hnr92k/config.json":return BUNDLE/"config.json"
        if relative.endswith("frozen_gtex_hallmark_probe.npz"):return BUNDLE/"frozen_gtex_hallmark_probe.npz"
    return candidate

def load_benchmark_json(path):
    def convert(x):
        if isinstance(x,str) and x.startswith("external_assets/"):return str(external_asset(x))
        if isinstance(x,str) and x.startswith("../"):
            name=x.split("/")[1]
            aliases={"bridge_hallmark_representation":"_support/bridge_hallmark_representation","tcga_downstream":"cancer_survival","tcga_archs4_state_retrieval":"hallmark_retrieval","tcga_imputation":"imputation","cross_species_mtle":"cross_species_epilepsy","zhong_gene_biology":"gene_function_prediction","static_gene_embeddings":"representation_analysis"}
            if name in aliases:return str(ROOT/"benchmarks"/aliases[name]/"/".join(x.split("/")[2:]))
        if isinstance(x,list):return [convert(v) for v in x]
        if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
        return x
    return convert(json.loads(Path(path).read_text()))
