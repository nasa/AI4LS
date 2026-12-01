# Cross-species epilepsy

Human MTLE and mouse kainate contrasts, including phase-specific representation directions and pathway comparisons.

## Report

Open [cross_species_epilepsy.ipynb](cross_species_epilepsy.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark cross_species_epilepsy
```

## Files

- `cross_species_epilepsy.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Cross-species concordance is descriptive; species, experimental design and disease stage differ.
