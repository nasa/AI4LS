# Cancer survival

Five-fold out-of-fold survival prediction across 32 TCGA cancers using frozen representations and linear/MLP Cox heads.

## Report

Open [cancer_survival.ipynb](cancer_survival.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark cancer_survival
```

## Files

- `cancer_survival.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Patient/tumor contexts and event counts are reported in the notebook. Pretraining exposure and cohort transfer limit generalization claims.
