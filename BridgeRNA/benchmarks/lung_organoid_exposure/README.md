# Lung organoid exposure

Organoid expression QC, frozen sample representations, ARCHS4 retrieval and predicted Hallmark profiles.

## Report

Open [lung_organoid_exposure.ipynb](lung_organoid_exposure.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark lung_organoid_exposure
```

## Files

- `lung_organoid_exposure.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Descriptive analysis: donors, biological replication, dose, timing and batches require confirmation before inferential interpretation.
