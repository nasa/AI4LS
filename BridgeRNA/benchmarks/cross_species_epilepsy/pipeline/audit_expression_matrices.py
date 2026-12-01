#!/usr/bin/env python3
"""Audit deposited GSE256068/GSE319769 matrices without running Bridge.

This script computes matrix semantics/QA, accession mapping, vocabulary coverage,
and a mouse count-to-TPM feasibility check. It does not persist an expression
matrix or invoke the model.
"""

from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_soft(path: Path) -> pd.DataFrame:
    records: list[dict] = []
    current: dict | None = None
    with __import__("gzip").open(path, "rt", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith("^SAMPLE = "):
                if current:
                    records.append(current)
                current = {"gsm": line.split(" = ", 1)[1]}
            elif current is not None and line.startswith("!Sample_") and " = " in line:
                key, value = line[8:].split(" = ", 1)
                if key == "characteristics_ch1":
                    k, _, v = value.partition(": ")
                    current[f"characteristic_{k.strip().lower().replace(' ', '_')}"] = v.strip()
                elif key in {"title", "description", "source_name_ch1", "geo_accession"}:
                    current[key] = value
        if current:
            records.append(current)
    return pd.DataFrame(records)


def numeric_summary(name: str, frame: pd.DataFrame, units: str) -> dict:
    values = frame.to_numpy(dtype=float)
    q = np.quantile(values, [0, 0.01, 0.5, 0.99, 1])
    sums = values.sum(axis=0)
    return {
        "matrix": name, "expression_units": units,
        "genes": int(frame.shape[0]), "samples": int(frame.shape[1]),
        "row_id_example": str(frame.index[0]), "column_id_example": str(frame.columns[0]),
        "duplicate_rows": int(frame.index.duplicated().sum()),
        "duplicate_columns": int(frame.columns.duplicated().sum()),
        "missing_values": int(frame.isna().sum().sum()),
        "nonfinite_values": int((~np.isfinite(values)).sum()),
        "integer_value_fraction": float(np.isclose(values, np.rint(values)).mean()),
        "zero_fraction": float((values == 0).mean()), "negative_fraction": float((values < 0).mean()),
        "minimum": float(q[0]), "p01": float(q[1]), "median": float(q[2]),
        "p99": float(q[3]), "maximum": float(q[4]),
        "column_sum_min": float(sums.min()), "column_sum_median": float(np.median(sums)),
        "column_sum_max": float(sums.max()),
    }


def coverage_row(species: str, matrix: str, source_ids: pd.Index, mapped: pd.Series,
                 vocab: set[str], units: str, status: str,
                 tpm: pd.DataFrame | None = None) -> dict:
    mapped = mapped.reindex(source_ids)
    valid = mapped.dropna().astype(str)
    duplicated = int(valid.duplicated(keep=False).sum())
    unique = set(valid)
    bridge = unique & vocab
    fractions = None
    if tpm is not None:
        row_symbols = mapped.reindex(tpm.index)
        mask = row_symbols.isin(vocab).to_numpy()
        denominator = tpm.sum(axis=0).to_numpy(dtype=float)
        numerator = tpm.iloc[mask].sum(axis=0).to_numpy(dtype=float)
        fractions = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return {
        "species": species, "matrix": matrix, "expression_units": units,
        "bridge_input_status": status, "source_genes": len(source_ids),
        "genes_in_tpm_calculation": np.nan if tpm is None else len(tpm.index),
        "mapped_genes": len(valid), "unique_mapped_genes": len(unique),
        "bridge_vocabulary_genes": len(vocab), "bridge_genes_present": len(bridge),
        "bridge_genes_absent": len(vocab - bridge),
        "vocabulary_coverage_percent": 100 * len(bridge) / len(vocab),
        "duplicate_mapping_rows": duplicated, "unmapped_genes": len(source_ids) - len(valid),
        "bridge_tpm_fraction_min": np.nan if fractions is None else float(np.nanmin(fractions)),
        "bridge_tpm_fraction_median": np.nan if fractions is None else float(np.nanmedian(fractions)),
        "bridge_tpm_fraction_max": np.nan if fractions is None else float(np.nanmax(fractions)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--mouse-dir", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--exposure-manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    human_raw = pd.read_csv(args.human_dir / "GSE256068_raw_data.csv.gz", sep=r"\s+", index_col=0)
    human_processed = pd.read_csv(args.human_dir / "GSE256068_processed_data.csv.gz", sep=r"\s+", index_col=0)
    human_ncbi_counts = pd.read_csv(args.human_dir / "GSE256068_raw_counts_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
    human_ncbi_tpm = pd.read_csv(args.human_dir / "GSE256068_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
    mouse_counts = pd.read_csv(args.mouse_dir / "GSE319769_raw_counts_All_Samples.txt.gz", sep="\t", index_col=0)

    hmeta = read_soft(args.human_dir / "GSE256068_family.soft.gz")
    mmeta = read_soft(args.mouse_dir / "GSE319769_family.soft.gz")
    h_desc_to_gsm = hmeta.drop_duplicates("description").set_index("description")["gsm"]
    m_title_to_gsm = mmeta.drop_duplicates("title").set_index("title")["gsm"]
    assert set(human_raw.columns) == set(h_desc_to_gsm.index)
    assert set(human_processed.columns) == set(h_desc_to_gsm.index)
    assert set(mouse_counts.columns) == set(m_title_to_gsm.index)
    assert human_processed.index.isin(human_raw.index).all()
    assert np.array_equal(human_processed.to_numpy(), human_raw.loc[human_processed.index].to_numpy())

    matrix_rows = [
        numeric_summary("GSE256068 submitter raw_data", human_raw,
                        "TMM-normalized limma-voom log2 expression; despite filename, not raw counts"),
        numeric_summary("GSE256068 submitter processed_data", human_processed,
                        "unchanged 19,999-gene subset of submitter raw_data voom matrix"),
        numeric_summary("GSE256068 NCBI raw counts", human_ncbi_counts,
                        "integer featureCounts generated independently by NCBI"),
        numeric_summary("GSE256068 NCBI TPM", human_ncbi_tpm,
                        "TPM generated independently by NCBI from featureCounts and Annotation Release 109.20190905"),
        numeric_summary("GSE319769 submitter raw counts", mouse_counts,
                        "integer HTSeq intersection-strict gene counts; GRCm39 Ensembl release 112"),
    ]

    exposure = pd.read_csv(args.exposure_manifest)
    hcand = exposure.loc[(exposure.species == "human") & (exposure.bioproject == "PRJNA1077986")].copy()
    hcand["matrix_available"] = hcand.gsm.isin(human_ncbi_tpm.columns)
    hcand["matrix_column"] = np.where(hcand.matrix_available, hcand.gsm, pd.NA)
    hcand["matrix_source"] = np.where(hcand.matrix_available, "NCBI-generated deposited TPM", "missing from NCBI count pipeline")
    mcand = exposure.loc[(exposure.species == "mouse") & (exposure.bioproject == "PRJNA1425071")].copy()
    title_to_gsm = m_title_to_gsm.to_dict()
    gsm_to_title = {v: k for k, v in title_to_gsm.items()}
    mcand["matrix_available"] = mcand.gsm.isin(gsm_to_title)
    mcand["matrix_column"] = mcand.gsm.map(gsm_to_title)
    mcand["matrix_source"] = "submitter HTSeq counts"
    primary_manifest = pd.concat([hcand, mcand], ignore_index=True, sort=False)
    primary_manifest.to_csv(args.output_dir / "primary_matrix_sample_manifest.csv", index=False)

    for row in matrix_rows:
        if row["matrix"] == "GSE256068 NCBI TPM":
            row["columns_mapped_to_geo"] = int(sum(c in set(hmeta.gsm) for c in human_ncbi_tpm.columns))
            row["primary_samples_present"] = int(hcand.matrix_available.sum())
            row["primary_samples_expected"] = len(hcand)
        elif row["matrix"].startswith("GSE256068 submitter"):
            row["columns_mapped_to_geo"] = len(human_raw.columns)
            row["primary_samples_present"] = len(hcand)
            row["primary_samples_expected"] = len(hcand)
        elif row["matrix"] == "GSE319769 submitter raw counts":
            row["columns_mapped_to_geo"] = len(mouse_counts.columns)
            row["primary_samples_present"] = int(mcand.matrix_available.sum())
            row["primary_samples_expected"] = len(mcand)
    pd.DataFrame(matrix_rows).to_csv(args.output_dir / "expression_matrix_audit.csv", index=False)

    vocab_frame = pd.read_csv(args.repo_root / "data/ensembl/canonical_genes.csv")
    vocab = set(vocab_frame.gene_symbol.astype(str))
    assert len(vocab) == 15165
    ortho = pd.read_csv(args.repo_root / "data/ensembl/orthologs_one2one.txt", sep="\t")
    human_ens = (ortho.dropna(subset=["Human gene stable ID", "Human gene name"])
                 .assign(key=lambda x: x["Human gene stable ID"].astype(str).str.split(".").str[0])
                 .drop_duplicates("key").set_index("key")["Human gene name"])
    mouse_sym = (ortho.loc[ortho["Human homology type"].eq("ortholog_one2one")]
                 .dropna(subset=["Gene name", "Human gene name"])
                 .drop_duplicates("Gene name").set_index("Gene name")["Human gene name"])
    annot = pd.read_csv(
        args.human_dir / "Human.GRCh38.p13.annot.tsv", sep="\t",
        dtype={"GeneID": str}, low_memory=False,
    )
    ncbi_sym = annot.drop_duplicates("GeneID").set_index("GeneID")["Symbol"]
    human_ncbi_tpm.index = human_ncbi_tpm.index.astype(str)

    mouse_lengths_path = args.repo_root / "data/gencode/gencode_v49_mouse_gene_exon_lengths.csv"
    mouse_lengths = pd.read_csv(mouse_lengths_path).drop_duplicates("gene_symbol").set_index("gene_symbol")["exon_length"]
    lengths = mouse_lengths.reindex(mouse_counts.index)
    length_mask = lengths.notna() & lengths.gt(0)
    rpk = mouse_counts.loc[length_mask].div(lengths.loc[length_mask] / 1000, axis=0)
    mouse_tpm = rpk.div(rpk.sum(axis=0), axis=1) * 1e6

    primary_human_tpm = human_ncbi_tpm.loc[:, hcand.loc[hcand.matrix_available, "gsm"]]
    coverage = [
        coverage_row("human", "GSE256068 submitter raw_data", human_raw.index,
                     human_ens, vocab, "limma-voom log2 expression", "not usable as Bridge input"),
        coverage_row("human", "GSE256068 NCBI TPM", human_ncbi_tpm.index,
                     ncbi_sym, vocab, "deposited TPM", "Bridge-ready TPM", human_ncbi_tpm),
        coverage_row("human", "GSE256068 NCBI TPM (strict primary 68)", human_ncbi_tpm.index,
                     ncbi_sym, vocab, "deposited TPM", "Bridge-ready TPM", primary_human_tpm),
        coverage_row("mouse", "GSE319769 HTSeq counts + repository GENCODE v49 lengths",
                     mouse_counts.index, mouse_sym, vocab, "TPM approximated from counts and exon-union lengths",
                     "TPM approximable from gene counts + gene lengths", mouse_tpm),
    ]
    pd.DataFrame(coverage).to_csv(args.output_dir / "bridge_gene_coverage.csv", index=False)
    missing_rows = []
    for species, matrix, symbols in [
        ("human", "GSE256068 NCBI TPM", set(ncbi_sym.reindex(human_ncbi_tpm.index).dropna().astype(str))),
        ("mouse", "GSE319769 HTSeq counts mapped by validated one-to-one orthologs", set(mouse_sym.reindex(mouse_counts.index).dropna().astype(str))),
    ]:
        missing_rows.extend({"species": species, "matrix": matrix, "bridge_gene": gene}
                            for gene in sorted(vocab - symbols))
    pd.DataFrame(missing_rows, columns=["species", "matrix", "bridge_gene"]).to_csv(
        args.output_dir / "bridge_genes_absent_from_primary_matrices.csv", index=False)

    provenance = {
        "correction": "The first audit missed GEO-level matrices. This audit directly inspected all listed files.",
        "no_fastq_downloaded": True, "bridge_inference_run": False,
        "human_submitter_method": "Salmon v0.11.3 against GENCODE v33 transcriptome; tximport gene summary; TMM; limma voom",
        "human_ncbi_method": "HISAT2 to GRCh38.p13; featureCounts; Annotation Release 109.20190905; NCBI-computed TPM",
        "mouse_method": "FASTP 0.21.0; STAR 2.7.10; HTSeq intersection-strict; GRCm39 Ensembl 112",
        "repository_mouse_lengths": str(mouse_lengths_path.relative_to(args.repo_root)),
        "repository_mouse_lengths_sha256": sha256(mouse_lengths_path),
        "repository_human_lengths": "data/gencode/gencode_v49_gene_exon_lengths.csv",
        "repository_human_lengths_sha256": sha256(args.repo_root / "data/gencode/gencode_v49_gene_exon_lengths.csv"),
        "canonical_vocabulary_sha256": sha256(args.repo_root / "data/ensembl/canonical_genes.csv"),
        "ortholog_mapping_sha256": sha256(args.repo_root / "data/ensembl/orthologs_one2one.txt"),
        "files": {str(path): sha256(path) for path in [
            args.human_dir / "GSE256068_raw_data.csv.gz",
            args.human_dir / "GSE256068_processed_data.csv.gz",
            args.human_dir / "GSE256068_raw_counts_GRCh38.p13_NCBI.tsv.gz",
            args.human_dir / "GSE256068_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz",
            args.mouse_dir / "GSE319769_raw_counts_All_Samples.txt.gz",
        ]},
    }
    (args.output_dir / "expression_matrix_audit_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
