#!/usr/bin/env python3
"""Audit MTLE benchmark samples against the exact local ARCHS4 training split.

The script deliberately uses accession mappings from NCBI RunInfo rather than
inferring exposure from dates or filenames.  It emits one row per final human
biological unit and per mouse sample.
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
import json
import re
from pathlib import Path

import h5py
import pandas as pd

OUTLIERS = {
    "SRR10867969", "SRR10868146", "SRR10868129", "SRR10868083",
    "SRR15406573", "SRR28007092", "SRR3628384",
    "SRR16522693SRR16522703", "SRR16522694SRR16522704",
    "SRR16522692SRR16522702",
}


def decode(values) -> set[str]:
    return {
        x.decode() if isinstance(x, bytes) else str(x)
        for x in values
    }


def load_archs4_ids(root: Path, species: str) -> set[str]:
    with h5py.File(root / f"{species}_gene_v2.5.h5", "r") as handle:
        return decode(handle["meta/samples/geo_accession"][:])


def load_runinfo(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("PRJNA*.csv")):
        frame = pd.read_csv(path, low_memory=False)
        frame["queried_bioproject"] = path.stem
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No RunInfo CSV files found under {folder}")
    return pd.concat(frames, ignore_index=True)


def srrs(value: str) -> list[str]:
    return re.findall(r"SRR\d+", str(value))


def exposure_category(exact_train: bool, study_train: bool, mapped: bool) -> str:
    if exact_train:
        return "exact-sample seen"
    if study_train:
        return "study-seen / sample-unseen"
    if mapped:
        return "study-unseen"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--runinfo-dir", type=Path, required=True)
    parser.add_argument("--archs4-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.archs4_root / "training/sample_split/train_samples.parquet"
    train = pd.read_parquet(train_path)
    train_ids = {
        species: set(train.loc[train.species == species, "gsm_accession"].astype(str))
        for species in ("human", "mouse")
    }
    archs4_ids = {
        species: load_archs4_ids(args.archs4_root, species)
        for species in ("human", "mouse")
    }
    runinfo = load_runinfo(args.runinfo_dir)
    run_lookup = runinfo.drop_duplicates("Run").set_index("Run")

    # All identifiable GEO samples in each originating BioProject, not merely
    # samples retained by the paper, define study-level pretraining exposure.
    study_gsms: dict[tuple[str, str], set[str]] = {}
    for species, scientific_name in (("human", "Homo sapiens"), ("mouse", "Mus musculus")):
        subset = runinfo.loc[runinfo.ScientificName.eq(scientific_name)]
        for project, group in subset.groupby("BioProject"):
            study_gsms[(species, project)] = {
                x for x in group.SampleName.dropna().astype(str) if x.startswith("GSM")
            }

    human = pd.read_excel(args.supplement, sheet_name="S3", header=7)
    human = human.loc[~human.Sample_name.astype(str).isin(OUTLIERS)].copy()
    assert len(human) == 243
    records: list[dict] = []
    for _, row in human.iterrows():
        runs = srrs(row.Sample_name)
        mapped_rows = run_lookup.reindex(runs)
        gsms = sorted({
            str(x) for x in mapped_rows.SampleName.dropna()
            if str(x).startswith("GSM")
        })
        srs = sorted(set(mapped_rows.Sample.dropna().astype(str)))
        biosamples = sorted(set(mapped_rows.BioSample.dropna().astype(str)))
        experiments = sorted(set(mapped_rows.Experiment.dropna().astype(str)))
        project = str(row.PRJNA)
        project_gsms = study_gsms.get(("human", project), set())
        exact_archs4 = any(x in archs4_ids["human"] for x in gsms)
        exact_train = any(x in train_ids["human"] for x in gsms)
        study_train = any(x in train_ids["human"] for x in project_gsms)
        mapped = len(mapped_rows.dropna(how="all")) == len(runs) and bool(runs)
        records.append({
            "species": "human", "benchmark_sample_id": row.Sample_name,
            "sra_run": ";".join(runs), "sra_sample": ";".join(srs),
            "sra_experiment": ";".join(experiments), "biosample": ";".join(biosamples),
            "gsm": ";".join(gsms), "gse": str(row.GEO).strip() if pd.notna(row.GEO) else "",
            "bioproject": project, "originating_study": project,
            "tissue": row.Brain_location_subregion, "phenotype": row.Diagnosis,
            "subgroup": "MTLE-HS" if row.Hippocampal_sclerosis == "yes" else (
                "MTLE-non-HS" if row.Diagnosis == "Mesial temporal lobe epilepsy" else "control"),
            "model": "", "induction": "", "phase": "", "sex": row.Sex,
            "exact_sample_present_archs4": exact_archs4,
            "exact_sample_present_bridge_pretraining": exact_train,
            "same_study_present_bridge_pretraining": study_train,
            "exposure_category": exposure_category(exact_train, study_train, mapped),
            "mapping_evidence": "NCBI RunInfo SRR-to-GSM/BioSample plus local H5/train split",
        })

    rodents = pd.read_excel(args.supplement, sheet_name="S4", header=7)
    mouse = rodents.loc[rodents["SIALAP-Species"].eq("Musmusculus")].copy()
    assert len(mouse) == 290
    gsm_rows = runinfo.dropna(subset=["SampleName"]).drop_duplicates("SampleName").set_index("SampleName")
    for _, row in mouse.iterrows():
        gsm = str(row.GSM)
        info = gsm_rows.loc[gsm] if gsm in gsm_rows.index else None
        project = str(row.PRJNA)
        project_gsms = study_gsms.get(("mouse", project), set())
        exact_archs4 = gsm in archs4_ids["mouse"]
        exact_train = gsm in train_ids["mouse"]
        study_train = any(x in train_ids["mouse"] for x in project_gsms)
        mapped = info is not None
        records.append({
            "species": "mouse", "benchmark_sample_id": gsm,
            "sra_run": str(info.Run) if mapped else "",
            "sra_sample": str(info.Sample) if mapped else "",
            "sra_experiment": str(info.Experiment) if mapped else "",
            "biosample": str(info.BioSample) if mapped else "", "gsm": gsm,
            "gse": str(row.GEO).strip(), "bioproject": project,
            "originating_study": project, "tissue": row.Region,
            "phenotype": row.Case_Control, "subgroup": row.Case_Control.lower(),
            "model": row.SIALAP, "induction": row["SIALAP-Induction"],
            "phase": row["SIALAP-Phase(days)"], "sex": row.Sex,
            "exact_sample_present_archs4": exact_archs4,
            "exact_sample_present_bridge_pretraining": exact_train,
            "same_study_present_bridge_pretraining": study_train,
            "exposure_category": exposure_category(exact_train, study_train, mapped),
            "mapping_evidence": "NCBI RunInfo GSM-to-SRR/BioSample plus local H5/train split",
        })

    manifest = pd.DataFrame(records)
    manifest.to_csv(args.output_dir / "pretraining_exposure_manifest.csv", index=False)

    summary_parts = []
    groupings = [
        ("species", ["species"]),
        ("phenotype", ["species", "phenotype"]),
        ("subgroup", ["species", "subgroup"]),
        ("study", ["species", "bioproject"]),
        ("mouse_model", ["species", "model"]),
        ("mouse_induction", ["species", "induction"]),
        ("mouse_phase", ["species", "phase"]),
    ]
    categories = ["exact-sample seen", "study-seen / sample-unseen", "study-unseen", "unknown"]
    for level, cols in groupings:
        data = manifest
        if level.startswith("mouse_"):
            data = data.loc[data.species.eq("mouse")]
        tab = data.groupby(cols + ["exposure_category"], dropna=False).size().unstack(fill_value=0)
        tab = tab.reindex(columns=categories, fill_value=0).reset_index()
        tab.insert(0, "summary_level", level)
        tab["n"] = tab[categories].sum(axis=1)
        for category in categories:
            tab[f"{category}_percent"] = 100.0 * tab[category] / tab["n"]
        summary_parts.append(tab)
    summary = pd.concat(summary_parts, ignore_index=True, sort=False)
    summary.to_csv(args.output_dir / "pretraining_exposure_summary.csv", index=False)

    provenance = {
        "archs4_root": str(args.archs4_root), "train_split": str(train_path),
        "split_metadata": _load_benchmark_json(train_path.parent / "split_reconstruction.json"),
        "human_h5": str(args.archs4_root / "human_gene_v2.5.h5"),
        "mouse_h5": str(args.archs4_root / "mouse_gene_v2.5.h5"),
        "classification_rule": "exact train GSM; else any train GSM in BioProject; else study-unseen when RunInfo mapping complete; otherwise unknown",
    }
    (args.output_dir / "pretraining_exposure_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
