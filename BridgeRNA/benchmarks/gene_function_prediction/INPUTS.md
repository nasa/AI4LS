# Analysis inputs

Gene-embedding benchmark reference data/splits, GO/OMIM labels, the canonical mapping, E0/E1/E2 representations and comparator assets when selected.

The saved notebook can be executed without these external inputs. To recompute
analyses, use the scripts in `pipeline/`, starting with `run_gene_pair_ablation.py` and its CLI help.
Keep the recorded cohorts, masks, folds, gene order and preprocessing consistent.
Required arrays, downloads and third-party implementations are not bundled.

## Resource locations

From the BridgeRNA project directory:

```bash
export BRIDGERNA_BENCHMARK_ASSETS=/path/to/benchmark_assets
export BRIDGERNA_MODEL_BUNDLE=/path/to/model_bundle
python benchmarks/check_inputs.py --benchmark gene_function_prediction
```

The asset directory mirrors the relative `data/`, `embeddings/` and `model/`
locations referenced in the scripts/configuration. The model bundle uses the
same layout as `from_pretrained`. Packaged canonical genes, orthologs and gene
lengths are resolved automatically. Shared analysis code is under
`benchmarks/_support/`; its generated inputs/outputs are not bundled.

`check_inputs.py` lists external resource references and whether they are present.
The inventory includes optional controls/extensions; it is not an assertion that
every listed file is required by every command. Inspect `config.json` when present
and the selected script's arguments before running a full analysis. Supply exact
reference gene/sample order and source versions from the saved provenance.

## Validation scope

The included report is executed from saved evidence. Pipeline source is provided
for recomputation, with configurable resource paths. Full data preparation,
inference, fitting and expensive statistical runs were not repeated during
packaging. Source compilation and resource resolution are checked separately
from scientific reproduction. See the benchmark validation index for status.
