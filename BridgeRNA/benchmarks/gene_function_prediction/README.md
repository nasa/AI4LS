# Gene-function prediction

Single-gene and gene-pair prediction using static and contextual gene representations with expression controls.

## Report

Open [gene_function_prediction.ipynb](gene_function_prediction.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark gene_function_prediction
```

## Files

- `gene_function_prediction.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Task-specific gene coverage, split design and control results define the scope of each comparison.
