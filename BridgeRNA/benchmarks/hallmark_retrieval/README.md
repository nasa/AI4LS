# Hallmark retrieval

Functional-profile retrieval of ARCHS4 samples using a frozen GTEx-trained 50-Hallmark head, with human and mouse follow-up analyses.

## Report

Open [hallmark_retrieval.ipynb](hallmark_retrieval.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark hallmark_retrieval
```

## Files

- `hallmark_retrieval.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Similarity in the ranking score space is selection-conditioned; predicted Hallmark scores are not direct pathway measurements.
