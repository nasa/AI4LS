# Drug response

Held-out-cell-line IC50 prediction with frozen representations and expression/PCA controls.

## Report

Open [drug_response.ipynb](drug_response.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark drug_response
```

## Files

- `drug_response.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Known-screen prediction does not test unseen compounds. The expression source has preprocessing qualifications detailed in the notebook.
