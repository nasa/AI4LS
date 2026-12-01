# Representation analysis

Static gene identity, layer-wise functional neighborhoods, context variation and expression/coexpression controls.

## Report

Open [representation_analysis.ipynb](representation_analysis.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark representation_analysis
```

## Files

- `representation_analysis.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

UMAP is descriptive. Controlled prediction and enrichment endpoints have separate evaluation units and uncertainty definitions.
