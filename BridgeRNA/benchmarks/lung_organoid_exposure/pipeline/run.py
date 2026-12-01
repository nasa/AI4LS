"""Prepare lung organoid expression and retrieve human ARCHS4 neighbors."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks/hallmark_retrieval/pipeline"))
from bridgerna_benchmark_compat.encode import encode_matrix
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.vocab import load_canonical_genes
from run_benchmark import apply_probe, exact_topk

GROUPS = ["CTRL", "JSC", "J_PLUS_G", "WS"]
CONTRASTS = [("JSC", "CTRL"), ("J_PLUS_G", "CTRL"), ("WS", "CTRL"), ("J_PLUS_G", "JSC")]
TOP_K = 100
CAP = 3
COUNTS = _external_asset('example/gene_counts.txt')
VOCAB = _external_asset('data/ensembl/canonical_genes.csv')
SYSTEM = _external_asset('embeddings/hallmark_system')
ATLAS = _external_asset('embeddings/archs4')
MANIFEST = _external_asset('data/manifests')
CHECKPOINT = _external_asset('model/r7hnr92k/best_model.pt')
CONFIG = SYSTEM / "bridge_model_config.json"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(annotation, output):
    counts = pd.read_csv(COUNTS, skiprows=1, sep="\t").set_index("Geneid")
    samples = counts.columns[5:]
    assert sum("Undetermined_S0_L008" in name for name in samples) == 1
    records = []
    for f in samples:
        if "Undetermined_S0_L008" in f:
            continue
        match = re.fullmatch(r"(CTRL|JSC|J_PLUS_G|WS)_([0-9]+)_UMI_.*_dedup", Path(f).stem)
        assert match, f
        cohort, number = match.groups()
        records.append((f"{cohort}_{number}", cohort, f))
    manifest = pd.DataFrame(records, columns=["sample_id", "cohort", "count_column"]).set_index("sample_id")
    assert manifest.index.is_unique and manifest.cohort.value_counts().to_dict() == dict.fromkeys(GROUPS, 7)
    manifest.to_csv(output / "sample_manifest.csv")

    symbols = {}
    opener = gzip.open if annotation.suffix == ".gz" else open
    with opener(annotation, "rt") as handle:
        for line in handle:
            fields = line.rstrip().split("\t")
            if len(fields) == 9 and fields[2] == "gene":
                attributes = dict(re.findall(r'(\w+) "([^"]+)"', fields[8]))
                if "gene_name" in attributes:
                    symbols.setdefault(attributes["gene_id"], set()).add(attributes["gene_name"].upper())
    genes = load_canonical_genes(VOCAB)
    assert len(genes) == 15165 and len(set(genes)) == len(genes)
    assert genes == pd.read_csv(SYSTEM / "frozen_canonical_genes.csv").sort_values("model_index").gene.tolist()
    mapping = pd.DataFrame(index=counts.index)
    mapping["candidate_symbols"] = ["|".join(sorted(symbols.get(gene, []))) for gene in counts.index]
    mapping["status"] = "outside_vocabulary"
    mapping.loc[mapping.candidate_symbols.eq(""), "status"] = "unmapped"
    mapping.loc[mapping.candidate_symbols.str.contains("|", regex=False), "status"] = "ambiguous_id"
    canonical = mapping.candidate_symbols.isin(genes)
    collisions = canonical & mapping.candidate_symbols.duplicated(keep=False)
    mapping.loc[collisions, "status"] = "ambiguous_symbol"
    mapping.loc[canonical & ~collisions, "status"] = "mapped"
    retained = mapping.status.eq("mapped")
    mapped = mapping.loc[retained, "candidate_symbols"]
    mapping.loc[mapping.status.ne("outside_vocabulary")].to_csv(output / "gene_mapping.csv")
    mapping.status.value_counts().rename_axis("status").rename("gene_count").to_csv(output / "mapping_summary.csv")
    pd.DataFrame({"gene": genes, "mapped": np.isin(genes, mapped)}).to_csv(output / "canonical_coverage.csv", index=False)

    raw = counts.loc[:, manifest.count_column].set_axis(manifest.index, axis=1)
    assert counts.index.is_unique and (counts.Length > 0).all() and (raw >= 0).all().all()
    rate = raw.div(counts.Length, axis=0)
    assert (rate.sum() > 0).all()
    tpm = rate.div(rate.sum(), axis=1) * 1e6
    np.testing.assert_allclose(tpm.sum(), 1e6)
    aligned = tpm.loc[retained].set_axis(mapped).reindex(genes, fill_value=0).T
    assert aligned.index.equals(manifest.index) and aligned.columns.tolist() == genes
    expression = np.log1p(aligned.to_numpy(dtype=np.float32))
    assert expression.shape == (28, 15165) and np.isfinite(expression).all()

    qc = manifest[["cohort"]].assign(
        assigned_pairs=raw.sum(), detected_genes=raw.gt(0).sum(),
        detected_canonical_genes=aligned.gt(0).sum(axis=1), mapped_canonical_genes=len(mapped),
        count_fraction_retained=raw.loc[retained].sum() / raw.sum(),
        tpm_fraction_retained=aligned.sum(axis=1) / 1e6,
    )
    qc.to_csv(output / "sample_qc.csv")
    return manifest, expression


def load_atlas():
    spec = _load_benchmark_json(ATLAS / "hallmark_manifest.json")
    locations = pd.read_parquet(ATLAS / "sample_locations.parquet").sort_values("global_index")
    np.testing.assert_array_equal(locations.global_index, np.arange(spec["bridge"]["shape"][0]))
    human = locations.loc[locations.species_id.eq(0)]
    metadata = pd.read_parquet(MANIFEST / "archs4_sample_metadata_v2.5.parquet")
    exposure = pd.read_parquet(MANIFEST / "sample_manifest.parquet", columns=["gsm", "species", "study_exposure"])
    human = human.merge(metadata, left_on="geo_accession", right_on="gsm", validate="one_to_one")
    human = human.merge(exposure, on="gsm", validate="one_to_one")
    assert len(human) == spec["species_rows"]["human"] and human.species.eq("human").all()
    human["study"] = human.series_id.str.extract(r"(GSE\d+)", expand=False)
    bridge = np.memmap(ATLAS / spec["bridge"]["path"], dtype="float16", mode="r", shape=tuple(spec["bridge"]["shape"]))
    hallmark = np.load(ATLAS / spec["hallmark"]["path"], mmap_mode="r")
    assert hallmark.shape == tuple(spec["hallmark"]["shape"])
    return human, bridge, hallmark, spec


def search(manifest, embedding, scores, hallmarks, device, output):
    human, bridge, hallmark, spec = load_atlas()
    neighbors = []
    for method, query, atlas in [("Bridge-512", embedding, bridge), ("Hallmark-50", scores, hallmark)]:
        indices, similarities = exact_topk(query, atlas[human.global_index], TOP_K, device, 8,
                                          lambda message: print(message, flush=True), method)
        hits = human.iloc[indices.ravel()].reset_index(drop=True)
        hits.insert(0, "sample_id", np.repeat(manifest.index, TOP_K))
        hits.insert(1, "cohort", np.repeat(manifest.cohort.to_numpy(), TOP_K))
        hits.insert(2, "method", method)
        hits["rank"] = np.tile(np.arange(1, TOP_K + 1), len(manifest))
        hits["cosine"] = similarities.ravel()
        study_order = hits.dropna(subset=["study"]).groupby(["sample_id", "study"]).cumcount()
        hits["study_cap_retained"] = study_order.lt(CAP).reindex(hits.index, fill_value=False)
        neighbors.append(hits.drop(columns=["shard_idx", "shard_file", "row_in_shard"]))
    hits = pd.concat(neighbors, ignore_index=True)
    assert np.isfinite(hits.cosine).all()
    assert not hits.duplicated(["method", "sample_id", "gsm"]).any()
    hits.to_csv(output / "retrieved_samples.csv", index=False)
    retained = hits.loc[hits.study_cap_retained]
    vote_keys = ["method", "sample_id", "study"]
    assert retained.groupby(vote_keys).size().le(CAP).all()
    votes = retained.drop_duplicates(vote_keys)
    support = votes.groupby(["method", "study", "cohort"]).agg(
        organoids=("sample_id", "size"), median_best_rank=("rank", "median"),
    )
    complete = pd.MultiIndex.from_tuples(
        [(method, study, group) for method, study in support.index.droplevel("cohort").unique()
         for group in GROUPS], names=support.index.names
    )
    support = support.reindex(complete)
    support["organoids"] = support.organoids.fillna(0).astype(int)
    support["cohort_size"] = support.index.get_level_values("cohort").map(manifest.cohort.value_counts().reindex(GROUPS, fill_value=0))
    assert support.organoids.le(support.cohort_size).all()
    support.to_csv(output / "study_support.csv")
    coverage = hits.groupby(["method", "sample_id"]).agg(
        raw_hits=("rank", "size"), hits_with_study=("study", "count"),
        retained_hits=("study_cap_retained", "sum"), unique_studies=("study", "nunique"),
    )
    coverage.to_csv(output / "retrieval_coverage.csv")

    bridge_hits = retained.loc[retained.method.eq("Bridge-512")]
    profiles = pd.DataFrame(hallmark[bridge_hits.global_index], columns=hallmarks)
    profile = profiles.groupby([bridge_hits.sample_id.to_numpy(), bridge_hits.study.to_numpy()]).mean()
    profile.index.names = ["sample_id", "study"]
    profile.to_csv(output / "neighbor_study_hallmarks.csv")
    averaged = profile.groupby(level="sample_id").mean().reindex(manifest.index)
    assert np.isfinite(averaged.to_numpy()).all()
    averaged.join(manifest[["cohort"]]).to_csv(output / "neighbor_hallmarks.csv")
    return spec


def save_structure(manifest, expression, embedding, output):
    frames = []
    for label, values in [("Expression", expression), ("Bridge-512", embedding)]:
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(values)
        table = manifest[["cohort"]].assign(
            representation=label, PC1=coordinates[:, 0], PC2=coordinates[:, 1],
            PC1_variance=pca.explained_variance_ratio_[0], PC2_variance=pca.explained_variance_ratio_[1],
            control_centroid_distance=np.linalg.norm(values - values[manifest.cohort.eq("CTRL")].mean(axis=0), axis=1),
        )
        table["within_cohort_centroid_distance"] = np.nan
        for group in GROUPS:
            mask = manifest.cohort.eq(group)
            table.loc[mask, "within_cohort_centroid_distance"] = np.linalg.norm(
                values[mask] - values[mask].mean(axis=0), axis=1)
        frames.append(table)
    pd.concat(frames).to_csv(output / "sample_structure.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, default=BENCH / "work/Homo_sapiens.GRCh38.112.gtf.gz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    output = BENCH / ("work/pilot" if args.pilot else "results")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print("Starting count QC, frozen encoding and two exact human ARCHS4 searches.", flush=True)
    manifest, expression = prepare(args.annotation, output)
    probe_path = SYSTEM / "frozen_gtex_hallmark_probe.npz"
    contract = _load_benchmark_json(SYSTEM / "preprocessing_contract.json")
    checkpoint_hash = digest(CHECKPOINT)
    atlas_spec = _load_benchmark_json(ATLAS / "hallmark_manifest.json")
    assert checkpoint_hash == contract["bridge_checkpoint_sha256"] == atlas_spec["bridge_checkpoint_sha256"]
    assert digest(probe_path) == atlas_spec["hallmark_head_sha256"]
    print(f"Mapped {pd.read_csv(output / 'canonical_coverage.csv').mapped.sum():,} of {expression.shape[1]:,} canonical genes.", flush=True)
    if args.pilot:
        manifest, expression = manifest.iloc[:1], expression[:1]
    model, device = load_expression_performer(CHECKPOINT, CONFIG, expression.shape[1], args.device)
    embedding = encode_matrix(model, device, expression, batch_size=2)
    assert embedding.shape == (len(manifest), 512) and np.isfinite(embedding).all()
    del model
    with np.load(probe_path) as probe:
        hallmarks = probe["hallmarks"].astype(str).tolist()
        assert hallmarks == pd.read_csv(SYSTEM / "frozen_hallmark_order.csv").sort_values("pathway_index").hallmark.tolist()
        scores = apply_probe(embedding, probe)
    spec = search(manifest, embedding, scores, hallmarks, device, output)
    if not args.pilot:
        save_structure(manifest, expression, embedding, output)
        pathways = pd.DataFrame(scores, index=manifest.index, columns=hallmarks).join(manifest[["cohort"]])
        pathways.to_csv(output / "organoid_hallmarks.csv")
        means = pathways.groupby("cohort")[hallmarks].mean()
        pd.DataFrame({f"{a} vs {b}": means.loc[a] - means.loc[b] for a, b in CONTRASTS}).rename_axis(
            "hallmark").to_csv(output / "pathway_contrasts.csv")
        provenance = {
            "cohort_sizes": manifest.cohort.value_counts().to_dict(),
            "excluded": "Undetermined_S0_L008",
            "inputs_sha256": {str(p.resolve()): digest(p) for p in [COUNTS, args.annotation, VOCAB, CONFIG,
                                probe_path, MANIFEST / "sample_manifest.parquet",
                                MANIFEST / "archs4_sample_metadata_v2.5.parquet"]},
            "checkpoint_sha256": checkpoint_hash, "atlas_manifest": spec,
            "preprocessing": "featureCounts length, full-table TPM denominator, unique canonical symbols, zero-fill, natural log1p",
            "retrieval": {"top_k": TOP_K, "cap_per_study": CAP, "study_rule": "first GSE in ARCHS4 series_id",
                          "replenish_after_cap": False, "metric": "cosine", "species": "human"},
            "pathway_contrasts": CONTRASTS, "seed": None, "device": str(device),
            "limitations": ["Biological units, pairing, dose, time and batch unconfirmed",
                            "No radiation-only arm", "Public metadata and first-series grouping may be incomplete",
                            "Raw TPM and Hallmark scores may reflect platform or library differences"],
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Finished in {time.monotonic() - start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
