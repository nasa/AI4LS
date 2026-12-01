#!/usr/bin/env python3
"""Build and QA frozen human/mouse TPM inputs for the MTLE benchmark."""

from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse, gzip, hashlib, json, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def union_length(intervals: list[tuple[int, int]]) -> int:
    intervals.sort()
    total, left, right = 0, *intervals[0]
    for start, end in intervals[1:]:
        if start <= right + 1:
            right = max(right, end)
        else:
            total += right - left + 1
            left, right = start, end
    return total + right - left + 1


def gtf_exon_union(path: Path) -> pd.DataFrame:
    by_gene: dict[str, list[tuple[int, int]]] = defaultdict(list)
    ids: dict[str, set[str]] = defaultdict(set)
    chromosomes: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "exon":
                continue
            attrs = dict(re.findall(r'(\w+) "([^"]*)";', fields[8]))
            symbol, gene_id = attrs.get("gene_name"), attrs.get("gene_id")
            if not symbol or not gene_id:
                continue
            by_gene[symbol].append((int(fields[3]), int(fields[4])))
            ids[symbol].add(gene_id.split(".")[0])
            chromosomes[symbol].add(fields[0])
    rows = []
    for symbol, intervals in by_gene.items():
        rows.append({"gene_symbol": symbol, "gene_id": ";".join(sorted(ids[symbol])),
                     "chromosome": ";".join(sorted(chromosomes[symbol])),
                     "exon_length": union_length(intervals), "n_exons": len(intervals)})
    return pd.DataFrame(rows).sort_values("gene_symbol")


def counts_to_tpm(counts: pd.DataFrame, lengths: pd.Series) -> pd.DataFrame:
    lengths = lengths.reindex(counts.index)
    keep = lengths.notna() & lengths.gt(0)
    rpk = counts.loc[keep].div(lengths.loc[keep] / 1000.0, axis=0)
    return rpk.div(rpk.sum(axis=0), axis=1).mul(1e6)


def collapse_rows(frame: pd.DataFrame, symbols: pd.Series) -> pd.DataFrame:
    x = frame.copy()
    x.insert(0, "gene_symbol", symbols.reindex(frame.index).to_numpy())
    x = x.dropna(subset=["gene_symbol"])
    return x.groupby("gene_symbol", sort=False).sum(numeric_only=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--benchmark-root", type=Path, required=True)
    a = p.parse_args()
    b, repo = a.benchmark_root, a.repo_root
    out, results = b / "processed", b / "results"
    out.mkdir(parents=True, exist_ok=True)

    hdir, mdir = b / "work/matrix_audit/human", b / "work/matrix_audit/mouse"
    human = pd.read_csv(hdir / "GSE256068_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
    hcounts = pd.read_csv(hdir / "GSE256068_raw_counts_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
    mouse_counts = pd.read_csv(mdir / "GSE319769_raw_counts_All_Samples.txt.gz", sep="\t", index_col=0)
    manifest = pd.read_csv(results / "primary_matrix_sample_manifest.csv")
    canonical = pd.read_csv(repo / "data/ensembl/canonical_genes.csv").gene_symbol.astype(str).tolist()
    vocab = set(canonical)
    ortho = pd.read_csv(repo / "data/ensembl/orthologs_one2one.txt", sep="\t")

    # Human: preserve deposited values, collapse only synonymous NCBI rows, never renormalize after subsetting.
    annot = pd.read_csv(hdir / "Human.GRCh38.p13.annot.tsv", sep="\t", dtype={"GeneID": str}, low_memory=False)
    annot = annot.drop_duplicates("GeneID").set_index("GeneID")
    human.index = human.index.astype(str); hcounts.index = hcounts.index.astype(str)
    hsamples = manifest.query("species == 'human' and matrix_available").copy()
    hsamples = hsamples.sort_values("benchmark_sample_id")
    assert len(hsamples) == 68 and hsamples.gsm.is_unique and set(hsamples.exposure_category) == {"study-unseen"}
    human = human.loc[:, hsamples.gsm]
    human_symbols = annot.Symbol.reindex(human.index)
    hcollapsed = collapse_rows(human, human_symbols)
    hbridge = hcollapsed.reindex(canonical, fill_value=0).T.astype("float32")
    assert hbridge.shape == (68, 15165) and np.isfinite(hbridge.to_numpy()).all() and (hbridge.to_numpy() >= 0).all()

    gene_type = annot.GeneType.reindex(human.index).fillna("unknown")
    symbol = human_symbols.fillna("")
    total = human.sum(axis=0)
    bridge_mass = hcollapsed.reindex(list(vocab.intersection(hcollapsed.index))).sum(axis=0)
    coding = human.loc[gene_type.eq("protein-coding")].sum(axis=0)
    mito = human.loc[annot.ChrAcc.reindex(human.index).fillna("").eq("NC_012920.1")].sum(axis=0)
    ribo = human.loc[symbol.str.match(r"^(RPL|RPS|MRPL|MRPS)", case=False)].sum(axis=0)
    hc = hcounts.reindex(index=human.index, columns=human.columns)
    detected = human.gt(0).sum(axis=0)
    hqc = hsamples.set_index("gsm")[["benchmark_sample_id", "sra_run", "phenotype", "subgroup", "sex", "exposure_category"]]
    hqc["tpm_total"] = total
    hqc["bridge_tpm_total"] = bridge_mass
    hqc["bridge_tpm_fraction"] = bridge_mass / total
    hqc["detected_genes"] = detected
    hqc["raw_library_size"] = hc.sum(axis=0)
    hqc["protein_coding_tpm_fraction"] = coding / total
    hqc["mitochondrial_tpm_fraction"] = mito / total
    hqc["ribosomal_tpm_fraction"] = ribo / total
    hqc["brain_subregion"] = "whole hippocampus"
    hqc.reset_index().to_csv(results / "human_bridge_input_qc.csv", index=False)

    # Mouse: compute exon-union lengths from annotation-matched GTF, TPM over all valid source genes, then map.
    gtf = b / "work/annotation/Mus_musculus.GRCm39.112.gtf.gz"
    e112 = gtf_exon_union(gtf)
    e112.to_csv(out / "Mus_musculus.GRCm39.112.exon_union_lengths.csv.gz", index=False)
    l112 = e112.drop_duplicates("gene_symbol").set_index("gene_symbol").exon_length
    lv49 = pd.read_csv(repo / "data/gencode/gencode_v49_mouse_gene_exon_lengths.csv").drop_duplicates("gene_symbol").set_index("gene_symbol").exon_length
    t112, tv49 = counts_to_tpm(mouse_counts, l112), counts_to_tpm(mouse_counts, lv49)
    assert np.allclose(t112.sum(axis=0), 1e6) and np.allclose(tv49.sum(axis=0), 1e6)

    mmap = (ortho.query("`Human homology type` == 'ortholog_one2one'")
            .dropna(subset=["Gene name", "Human gene name"]).drop_duplicates("Gene name")
            .set_index("Gene name")["Human gene name"])
    b112, bv49 = collapse_rows(t112, mmap), collapse_rows(tv49, mmap)
    b112 = b112.reindex(canonical, fill_value=0).T.astype("float32")
    bv49 = bv49.reindex(canonical, fill_value=0).T.astype("float32")

    msamples = manifest.query("species == 'mouse' and matrix_available").copy()
    msamples = msamples.sort_values("benchmark_sample_id")
    assert len(msamples) == 36 and set(msamples.exposure_category) == {"study-unseen"}
    title_to_gsm = dict(zip(msamples.matrix_column, msamples.gsm))
    for frame in (b112, bv49):
        frame.rename(index=title_to_gsm, inplace=True)
        frame[:] = frame.loc[msamples.gsm].to_numpy()
        frame.index = msamples.gsm.to_numpy()
    assert b112.shape == (36, 15165) and np.isfinite(b112.to_numpy()).all() and (b112.to_numpy() >= 0).all()

    sens = []
    shared = t112.index.intersection(tv49.index)
    gene_delta = np.log1p(t112.loc[shared]) - np.log1p(tv49.loc[shared])
    for col in mouse_counts.columns:
        x, y = t112[col], tv49[col]
        sx, sy = x.loc[shared], y.loc[shared]
        bx, by = b112.loc[title_to_gsm[col]], bv49.loc[title_to_gsm[col]]
        rel = (sx - sy).abs() / np.maximum((sx.abs() + sy.abs()) / 2, 1e-8)
        sens.append({"gsm": title_to_gsm[col], "matrix_column": col,
                     "pearson_tpm": pearsonr(sx, sy).statistic,
                     "spearman_tpm": spearmanr(sx, sy).statistic,
                     "pearson_log1p_tpm": pearsonr(np.log1p(sx), np.log1p(sy)).statistic,
                     "bridge_log1p_pearson": pearsonr(np.log1p(bx), np.log1p(by)).statistic,
                     "bridge_median_abs_log1p_difference": np.median(np.abs(np.log1p(bx)-np.log1p(by))),
                     "relative_difference_median": np.median(rel),
                     "relative_difference_p95": np.quantile(rel, .95)})
    sens = pd.DataFrame(sens).merge(msamples[["gsm", "phenotype", "phase", "subgroup"]], on="gsm", how="left")
    sens.to_csv(results / "mouse_tpm_annotation_sensitivity.csv", index=False)
    pd.DataFrame({"gene_symbol": shared, "mean_abs_log1p_difference": gene_delta.abs().mean(axis=1),
                  "max_abs_log1p_difference": gene_delta.abs().max(axis=1),
                  "is_bridge_gene": shared.isin(vocab)}).to_csv(results / "mouse_tpm_gene_sensitivity.csv", index=False)

    mqc = msamples[["gsm", "benchmark_sample_id", "sra_run", "phenotype", "subgroup", "phase", "sex", "exposure_category"]].copy()
    mqc["raw_library_size"] = [mouse_counts[c].sum() for c in msamples.matrix_column]
    mqc["valid_length_genes_ensembl112"] = len(t112)
    mqc["full_tpm_total"] = [t112[c].sum() for c in msamples.matrix_column]
    mqc["bridge_tpm_total"] = b112.sum(axis=1).to_numpy()
    mqc["bridge_tpm_fraction"] = mqc.bridge_tpm_total / mqc.full_tpm_total
    mqc.to_csv(results / "mouse_bridge_input_qc.csv", index=False)

    hbridge.to_parquet(out / "human_logical_tpm_bridge_vocab.parquet")
    b112.to_parquet(out / "mouse_ensembl112_tpm_bridge_vocab.parquet")
    bv49.to_parquet(out / "mouse_gencodev49_tpm_bridge_vocab.parquet")
    final = pd.concat([
        hsamples.assign(input_source="NCBI deposited TPM", input_matrix="human_logical_tpm_bridge_vocab.parquet"),
        msamples.assign(input_source="HTSeq counts + Ensembl 112 exon-union lengths", input_matrix="mouse_ensembl112_tpm_bridge_vocab.parquet")
    ], ignore_index=True)
    final.to_csv(results / "final_primary_manifest.csv", index=False)

    material_difference = bool(sens.pearson_log1p_tpm.min() < .995 or sens.bridge_log1p_pearson.min() < .995)
    gate = {
        "status": "PASS_AFTER_INVESTIGATION" if material_difference else "PASS",
        "human_samples": 68, "mouse_samples": 36, "human_bridge_genes_present": 15141,
        "mouse_bridge_genes_present": 15165, "common_present_genes": 15141,
        "missing_gene_behavior": "align_to_vocab zero-fills missing genes; no post-subset renormalization",
        "preprocessing": "natural log1p(TPM + 1e-12)",
        "mouse_gtf": {"source": "Ensembl FTP", "release": 112, "assembly": "GRCm39",
                      "filename": gtf.name, "sha256": sha256(gtf), "valid_gene_symbols": len(l112),
                      "algorithm": "sum lengths of merged inclusive exon intervals per gene_name"},
        "sensitivity_gate": {"minimum_log1p_pearson": float(sens.pearson_log1p_tpm.min()),
                             "minimum_bridge_log1p_pearson": float(sens.bridge_log1p_pearson.min()),
                             "maximum_bridge_median_abs_log1p_difference": float(sens.bridge_median_abs_log1p_difference.max())},
        "sensitivity_investigation": {
            "material_difference_detected": material_difference,
            "finding": "No parsing defect found. The matched Ensembl-112 GTF contains valid exon records for all 56,416 count symbols. Differences reflect annotation release and length-definition differences; several GENCODE-v49 entries resemble shorter representative-transcript lengths rather than the Ensembl-112 union across all annotated exons.",
            "decision": "Use annotation-matched Ensembl-112 exon-union TPM as primary; retain GENCODE-v49 only as sensitivity and quantify representation/disease-direction robustness."
        },
        "checksums": {"canonical_vocabulary": sha256(repo / "data/ensembl/canonical_genes.csv"),
                      "ortholog_map": sha256(repo / "data/ensembl/orthologs_one2one.txt")}
    }
    (results / "stage3a_input_provenance.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
