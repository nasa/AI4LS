# Drug discovery

Disease-gene prioritization and cross-study terrestrial-to-spaceflight comparison using BRIDGE attribution and expression controls.

## Report

Open [drug_discovery.ipynb](drug_discovery.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark drug_discovery
```

## Files

- `drug_discovery.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Target-connected compounds are experimental hypotheses, not validated therapeutic recommendations.
