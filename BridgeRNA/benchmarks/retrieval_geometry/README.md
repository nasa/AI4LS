# Retrieval geometry

Technical identity retrieval, similarity geometry, whitening controls and tissue retrieval from frozen sample embeddings.

## Report

Open [retrieval_geometry.ipynb](retrieval_geometry.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark retrieval_geometry
```

## Files

- `retrieval_geometry.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

High cosine alone does not establish specific biological correspondence or independence from pretraining exposure.
