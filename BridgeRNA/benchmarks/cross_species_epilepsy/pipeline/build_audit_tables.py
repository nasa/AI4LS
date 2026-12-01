#!/usr/bin/env python3
"""Build Stage 0-2 cohort, study, compatibility, and contrast tables."""

from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse
import re
from pathlib import Path

import pandas as pd

OUTLIERS = {
    "SRR10867969", "SRR10868146", "SRR10868129", "SRR10868083",
    "SRR15406573", "SRR28007092", "SRR3628384",
    "SRR16522693SRR16522703", "SRR16522694SRR16522704",
    "SRR16522692SRR16522702",
}


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supplement", type=Path, required=True)
    ap.add_argument("--runinfo-dir", type=Path, required=True)
    ap.add_argument("--exposure-manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    initial_h = pd.read_excel(args.supplement, sheet_name="S2", header=5)
    selected_h = pd.read_excel(args.supplement, sheet_name="S3", header=7)
    rodents = pd.read_excel(args.supplement, sheet_name="S4", header=7)
    runinfo = pd.concat(
        [pd.read_csv(path, low_memory=False) for path in sorted(args.runinfo_dir.glob("PRJNA*.csv"))],
        ignore_index=True,
    ).drop_duplicates("Run")
    run_by_id = runinfo.set_index("Run")
    run_by_gsm = {key: frame for key, frame in runinfo.groupby(runinfo.SampleName.astype(str))}
    selected_h["publication_outlier"] = selected_h.Sample_name.astype(str).isin(OUTLIERS)
    selected_h["benchmark_eligible"] = ~selected_h.publication_outlier
    selected_h["species"] = "human"
    selected_h["biological_unit_id"] = selected_h.Sample_name.astype(str)
    selected_h["source_accessions"] = selected_h.Sample_name.astype(str).map(
        lambda x: ";".join(re.findall(r"SRR\d+", x)))
    def human_link(value, column):
        ids = re.findall(r"SRR\d+", str(value))
        frame = run_by_id.reindex(ids)
        return ";".join(sorted(set(frame[column].dropna().astype(str))))
    selected_h["sra_run"] = selected_h["source_accessions"]
    selected_h["sra_sample"] = selected_h.Sample_name.map(lambda x: human_link(x, "Sample"))
    selected_h["sra_experiment"] = selected_h.Sample_name.map(lambda x: human_link(x, "Experiment"))
    selected_h["biosample"] = selected_h.Sample_name.map(lambda x: human_link(x, "BioSample"))
    selected_h["gsm"] = selected_h.Sample_name.map(lambda x: human_link(x, "SampleName"))
    selected_h["sra_bioproject"] = selected_h.Sample_name.map(lambda x: human_link(x, "BioProject"))
    selected_h["condition"] = selected_h.Diagnosis.map({
        "Normal control": "control", "Mesial temporal lobe epilepsy": "MTLE"})
    selected_h["phenotype_detail"] = selected_h.apply(
        lambda x: "MTLE-HS" if x.Hippocampal_sclerosis == "yes" else
        ("MTLE-non-HS" if x.Diagnosis == "Mesial temporal lobe epilepsy" else "control"), axis=1)
    selected_h["tissue"] = "hippocampus"
    selected_h["subregion"] = selected_h.Brain_location_subregion
    selected_h["study"] = selected_h.PRJNA
    selected_h["gse"] = selected_h.GEO.map(clean)
    selected_h["model"] = ""
    selected_h["induction"] = ""
    selected_h["phase"] = ""
    selected_h["age"] = selected_h.Age_at_surgery
    selected_h["sex"] = selected_h.Sex
    selected_h["sequencing_platform"] = selected_h.Sequencing
    selected_h["library_layout"] = selected_h.Library_layout
    selected_h["benchmark_role"] = "primary_candidate"
    selected_h["exclusion_reason"] = selected_h.publication_outlier.map(
        {True: "publication molecular/PCA outlier", False: ""})

    rodents["species"] = rodents["SIALAP-Species"].map(
        {"Musmusculus": "mouse", "Rattusnorvegicus": "rat"})
    rodents["biological_unit_id"] = rodents.GSM.astype(str)
    def rodent_link(gsm, column):
        frame = run_by_gsm.get(str(gsm))
        return "" if frame is None else ";".join(sorted(set(frame[column].dropna().astype(str))))
    rodents["sra_run"] = rodents.GSM.map(lambda x: rodent_link(x, "Run"))
    rodents["source_accessions"] = rodents["sra_run"]
    rodents["sra_sample"] = rodents.GSM.map(lambda x: rodent_link(x, "Sample"))
    rodents["sra_experiment"] = rodents.GSM.map(lambda x: rodent_link(x, "Experiment"))
    rodents["biosample"] = rodents.GSM.map(lambda x: rodent_link(x, "BioSample"))
    rodents["gsm"] = rodents.GSM.astype(str)
    rodents["sra_bioproject"] = rodents.GSM.map(lambda x: rodent_link(x, "BioProject"))
    rodents["condition"] = rodents.Case_Control.str.lower()
    rodents["phenotype_detail"] = rodents.SIALAP
    rodents["tissue"] = "hippocampus"
    rodents["subregion"] = rodents.Region.str.replace("Hippocampus", "", regex=False).str.strip("-").replace("", "whole")
    rodents["study"] = rodents.PRJNA
    rodents["gse"] = rodents.GEO.map(clean)
    rodents["model"] = rodents.SIALAP
    rodents["induction"] = rodents["SIALAP-Induction"]
    rodents["phase"] = rodents["SIALAP-Phase(days)"]
    rodents["age"] = rodents.Age_weeks
    rodents["sex"] = rodents.Sex
    rodents["sequencing_platform"] = rodents.Sequencing
    rodents["library_layout"] = rodents.LibraryLayout
    rodents["publication_outlier"] = False
    rodents["benchmark_eligible"] = rodents.species.eq("mouse")
    rodents["benchmark_role"] = rodents.species.map({"mouse": "primary_candidate", "rat": "audit_only"})
    rodents["exclusion_reason"] = rodents.species.map({"mouse": "", "rat": "rat excluded from initial Bridge benchmark"})

    cols = ["species", "biological_unit_id", "source_accessions", "sra_run", "sra_sample",
            "sra_experiment", "biosample", "gsm", "study", "sra_bioproject", "gse",
            "condition", "phenotype_detail", "tissue", "subregion", "model", "induction",
            "phase", "age", "sex", "sequencing_platform", "library_layout",
            "publication_outlier", "benchmark_eligible", "benchmark_role", "exclusion_reason"]
    manifest = pd.concat([selected_h[cols], rodents[cols]], ignore_index=True)
    manifest.to_csv(args.output_dir / "sample_manifest.csv", index=False)

    exposure = pd.read_csv(args.exposure_manifest)
    exp_counts = exposure.groupby(["species", "bioproject", "exposure_category"]).size().unstack(fill_value=0)
    studies = []
    for project in sorted(set(initial_h.PRJNA) | set(rodents.PRJNA)):
        ih = initial_h.loc[initial_h.PRJNA.eq(project)]
        sh = selected_h.loc[selected_h.PRJNA.eq(project)]
        rr = rodents.loc[rodents.PRJNA.eq(project)]
        if len(ih):
            species = "human"; frame = sh
            initial_n = len(ih); pre_qc_n = len(sh); final_n = int(sh.benchmark_eligible.sum())
            conditions = ";".join(sorted(ih.Diagnosis.unique()))
            tissue = ";".join(sorted(ih.Brain_location.unique()))
        else:
            species = rr.species.iloc[0]; frame = rr
            initial_n = pre_qc_n = final_n = len(rr)
            conditions = ";".join(sorted(rr.Case_Control.unique()))
            tissue = ";".join(sorted(rr.Region.unique()))
        ec = exp_counts.loc[(species, project)] if (species, project) in exp_counts.index else pd.Series(dtype=int)
        if project == "PRJNA1077986":
            expression_status = "submitter voom matrices plus NCBI-generated raw counts/TPM; NCBI TPM covers 144/162 GSE samples"
            bridge_status = "Bridge-ready deposited TPM for 68/74 strict candidate samples"
            raw_data_status = "public FASTQ/SRA; not required for 68-sample strict matrix cohort"
        elif project == "PRJNA1425071":
            expression_status = "deposited 56,416-gene HTSeq raw-count matrix for all 36 samples"
            bridge_status = "TPM approximable from counts plus repository GENCODE v49 mouse exon-union lengths"
            raw_data_status = "public FASTQ/SRA; not required for count-based approximate TPM"
        else:
            expression_status = "processed-matrix availability not individually audited in corrected primary-study pass"
            bridge_status = "not yet classified"
            raw_data_status = "public FASTQ/SRA for retained samples"
        studies.append({
            "species": species, "bioproject": project,
            "gse": ";".join(sorted({clean(x) for x in frame.get("GEO", pd.Series(dtype=str)) if clean(x)})),
            "initial_collection_n": initial_n, "paper_pre_qc_analysis_n": pre_qc_n,
            "paper_final_n": final_n, "conditions": conditions, "tissues": tissue,
            "models": ";".join(sorted(frame.SIALAP.unique())) if species != "human" else "",
            "platforms": ";".join(sorted(frame.Sequencing.unique())),
            "library_layouts": ";".join(sorted((frame.Library_layout if species == "human" else frame.LibraryLayout).unique())),
            "expression_publication_status": expression_status,
            "bridge_input_status": bridge_status,
            "raw_data": raw_data_status,
            "exact_sample_seen": int(ec.get("exact-sample seen", 0)),
            "study_seen_sample_unseen": int(ec.get("study-seen / sample-unseen", 0)),
            "study_unseen": int(ec.get("study-unseen", 0)), "unknown": int(ec.get("unknown", 0)),
        })
    pd.DataFrame(studies).to_csv(args.output_dir / "study_summary.csv", index=False)

    contrasts = [
        ["H1", "human", "PRJNA1077986", "whole hippocampus", "control", "MTLE", 10, 58, "study-unseen", "primary deposited-TPM cohort; 57 HS and 1 non-HS; 6/74 publication-selected samples absent from NCBI TPM"],
        ["H1-full", "human", "PRJNA1077986", "whole hippocampus", "control", "MTLE", 12, 62, "study-unseen", "FASTQ-required sensitivity only; do not mix voom values with TPM"],
        ["H2", "human", "all final studies", "whole hippocampus", "control", "MTLE", 29, 114, "mixed", "sensitivity; phenotype strongly confounded with study"],
        ["H3", "human", "all final studies", "all hippocampal dissections", "control", "MTLE", 117, 126, "mixed", "sensitivity; mixes whole and subregions"],
        ["H4", "human", "all final studies", "hippocampus", "MTLE-non-HS", "MTLE-HS", 18, 108, "mixed", "exploratory; non-HS small and study-confounded"],
        ["M1", "mouse", "PRJNA1425071", "whole hippocampus", "control", "KAI intra-amygdala acute", 6, 6, "study-unseen", "standalone"],
        ["M2", "mouse", "PRJNA1425071", "whole hippocampus", "control", "KAI intra-amygdala intermediate", 6, 6, "study-unseen", "standalone"],
        ["M3", "mouse", "PRJNA1425071", "whole hippocampus", "control", "KAI intra-amygdala chronic", 6, 6, "study-unseen", "standalone"],
        ["M4", "mouse", "PRJNA1006742", "hippocampus CA1", "control", "pilocarpine hyperacute", 3, 6, "study-unseen", "small control group"],
        ["M5", "mouse", "PRJNA1006742", "hippocampus CA1", "control", "pilocarpine acute", 6, 9, "study-unseen", "standalone"],
        ["M6", "mouse", "PRJNA293972", "whole hippocampus", "shared control", "pilocarpine phase-specific", 2, 2, "study-unseen", "underpowered; same controls reused across phases"],
        ["M7", "mouse", "PRJNA388921", "hippocampus CA1", "matched control", "KAI intrahippocampal by phase", 12, 12, "seen/mixed", "strong published model; exposure sensitivity only"],
    ]
    pd.DataFrame(contrasts, columns=["contrast_id", "species", "study", "tissue", "reference", "target",
                                           "n_reference", "n_target", "exposure", "recommendation"]).to_csv(
        args.output_dir / "candidate_contrasts.csv", index=False)

    comparison = [
        ["usable final human RNA-seq N", "243 (143 whole-tissue)", "67", "MTLE larger but multi-study"],
        ["usable mouse RNA-seq N", "290", "36 clean unseen", "MTLE has more models"],
        ["study-unseen human N", "174 total; deposited TPM for 68/74 within PRJNA1077986", "67", "MTLE has healthy controls and disease in one study"],
        ["study-unseen mouse N", "68 across 3 studies", "36", "MTLE has 3 unseen induction/time structures"],
        ["strict tissue-matched unseen pair", "68 human whole hippocampus + 36 mouse whole hippocampus", "67 human liver + 36 mouse liver", "similar N; MTLE cleaner phenotype contrast"],
        ["human contrast", "normal control vs MTLE (mostly HS)", "early vs advanced fibrosis", "MTLE better answers disease-vs-control question"],
        ["TPM availability", "human deposited NCBI TPM for 68/74 strict candidates; mouse TPM approximable from complete HTSeq counts", "mouse TPM available; human conversion unresolved in liver audit", "MTLE primary can run without FASTQ with a stated mouse approximation"],
        ["Bridge vocabulary coverage", "human 15141/15165 (99.84%); mouse 15165/15165 after validated ortholog mapping", "established for available liver matrices", "MTLE now directly audited"],
        ["tissue matching", "whole hippocampus pair available", "liver pair available", "tie"],
        ["study/phenotype confounding", "primary PRJNA1077986 includes both groups; specimen source remains confounded", "human stages in one cohort", "both require covariate care"],
        ["mouse model diversity", "17 model-state groups; 5 adequately powered unseen contrasts", "one clean chronic CCl4 contrast", "MTLE stronger model-fidelity benchmark"],
        ["published external validation", "DE genes, GO programs, model-by-program correlations", "conserved genes/pathways and model comparisons", "both strong"],
        ["expected primary storage", "under 1 GB for deposited matrices, mapped TPM, embeddings, and audit products; no FASTQ scratch", "substantially lower with processed matrices", "both operationally feasible"],
        ["recommendation", "primary using 68-human deposited TPM and 36-mouse count-derived approximate TPM", "complementary secondary", "Proceed with MTLE primary; preserve normalization caveat"],
    ]
    pd.DataFrame(comparison, columns=["criterion", "mtle", "liver", "assessment"]).to_csv(
        args.output_dir / "liver_vs_mtle_comparison.csv", index=False)


if __name__ == "__main__":
    main()
