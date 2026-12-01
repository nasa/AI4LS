# Tissue and cancer classification

Linear accessibility of tissue and cancer labels in frozen sample representations, compared with PCA and expression.

## Report

Open [tissue_cancer_classification.ipynb](tissue_cancer_classification.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark tissue_cancer_classification
```

## Files

- `tissue_cancer_classification.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Pretraining exposure is not fully established; classification performance is not evidence of batch correction.
