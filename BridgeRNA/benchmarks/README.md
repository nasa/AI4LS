# BridgeRNA benchmarks

Scientific reports, saved numerical evidence and analysis pipelines.

| Benchmark | Question |
| --- | --- |
| [Imputation](imputation/) | How accurately are masked expression values reconstructed? |
| [Representation analysis](representation_analysis/) | How do gene representations change across layers and contexts? |
| [Gene-function prediction](gene_function_prediction/) | Do gene representations predict functional labels and relationships? |
| [Tissue/cancer classification](tissue_cancer_classification/) | How accessible are tissue and cancer labels from sample embeddings? |
| [Cancer survival](cancer_survival/) | How do frozen representations support survival prediction? |
| [Drug response](drug_response/) | How well do representations predict drug response in held-out cell lines? |
| [Drug discovery](drug_discovery/) | Which disease/response gene programs and target-connected compounds are prioritized? |
| [Retrieval geometry](retrieval_geometry/) | What makes a retrieved sample similar and specific? |
| [Hallmark retrieval](hallmark_retrieval/) | Can predicted functional profiles retrieve related reference samples? |
| [Cross-species epilepsy](cross_species_epilepsy/) | How do human and mouse epilepsy-associated changes correspond? |
| [Lung organoid exposure](lung_organoid_exposure/) | What structure and reference matches appear in the organoid data? |

## Run reports

From the BridgeRNA project directory:

```bash
python -m pip install -e '.[benchmarks]'
python benchmarks/run_reports.py
# Or select individual reports:
python benchmarks/run_reports.py --benchmark imputation hallmark_retrieval
```

Reports use included evidence and do not run model inference, training or network
requests. Each notebook describes the cohort, methods, results and limitations.
Lung organoid exposure remains descriptive pending experimental-design details.

## Recompute analyses

Each benchmark includes `pipeline/` scripts and `INPUTS.md`. Large datasets,
embeddings, checkpoints and third-party model packages must be supplied separately.
Set `BRIDGERNA_BENCHMARK_ASSETS` and `BRIDGERNA_MODEL_BUNDLE` as documented there.
The `_shared/` directory contains resource resolution and protocol adapters;
`_support/` contains dependencies shared by the full analysis pipelines.

Execution of cached reports and full recomputation are distinct validation levels.
See [validation results](validation.json) for the checks actually completed.
