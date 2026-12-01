# Selection and exclusions

The release is an intentionally selected, local candidate rather than a mirror.

| Development source | Decision and reason |
| --- | --- |
| `src/fm_embed/inference_model.py` | Copied unchanged: active Flash checkpoint architecture. |
| `src/fm_embed/reconstruction.py` | Copied unchanged: reusable masked reconstruction/scoring. |
| `src/fm_embed/species.py::counts_to_tpm` | Exact arithmetic extracted; private defaults removed. |
| `src/fm_embed/model.py`, `vocab.py`, `transform.py` | Behavior reviewed and adapted into strict portable loading/preprocessing; old permissive defaults and duplicate-ID behavior omitted. |
| `src/fm_embed/sources/` | Not copied: cohort-specific local paths, cache lookups and an outdated CPM recommendation. Generic explicit input preparation replaces these adapters. |
| `training/training scripts/train_flash.py` | Architecture/objective audited; full script excluded due legacy imports, cluster/data/tracking coupling. Portable continued-training recipe included, with its different scope declared. |
| Other `training/` implementations | Obsolete or alternative architectures; not compatible release defaults. |
| `model/r7hnr92k/best_model.pt` | Original includes optimizer/scheduler/scaler states. Extract only model tensors into external Hugging Face staging, never NASA Git. |
| `model/r7hnr92k/heads/gtex_hallmark/` | Frozen head staged outside Git; optional loader included. Human-target score limitations documented. |
| `data/ensembl/canonical_genes.csv` | Required exact ordered 15,165-gene vocabulary copied. |
| Ortholog and GENCODE length tables | Compact required resources copied locally; redistribution/provenance approval still pending. |
| Raw `data/`, ARCHS4/TCGA/GTEx/OSDR datasets | Excluded: size, privacy/access/redistribution terms, and unnecessary for installation. |
| `embeddings/`, benchmark `work/`, large arrays | Excluded: derived caches, no duplication. |
| `research/`, `research_archive/`, manuscript, internal reports | Excluded: exploratory, unpublished or unapproved material; no blind notebook migration. |
| Benchmark pipelines | Inspected, not blindly copied: most bind private cohorts and worktree caches. Portable masked-only evaluator and exact source protocol config supplied. Full historical comparison requires separately approved assets. |
| Benchmark figures, presentations, technical report | Not included: no explicit publication approval established; no scientific figure or report invented. |
| Third-party model trees/checkpoints (BulkFormer etc.) | Excluded: separate provenance, licenses, dependencies and weight access. |
| Root requirements/environment | Excluded: broad 219-package research environment; curated core/optional dependencies used instead. |
| `.git`, `.agents`, `.codex`, `.vscode`, credentials, `.env`, tracking logs | Excluded: private/internal or irrelevant to runtime. |
| `example/gene_counts.txt` | Excluded: 42 MB user data; synthetic, labelled examples supplied instead. |

`source_manifest.csv` maps copied/extracted original files and SHA256 hashes.
New wrappers, examples, tests and documentation were authored for portability;
they are not presented as unchanged historical implementations. Exact parity is
checked for core model outputs and the source TPM arithmetic.
