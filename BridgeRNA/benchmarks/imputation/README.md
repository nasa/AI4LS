# Gene expression imputation

Masked-expression reconstruction across six masking ratios and three seeds, compared with training-derived baselines and model comparators.

## Report

Open [imputation.ipynb](imputation.ipynb) to inspect the saved results. The notebook
uses included tables and figures; no model training, inference or network access
is required.

From the BridgeRNA project directory:

```bash
python -m pip install -e ".[benchmarks]"
python benchmarks/run_reports.py --benchmark imputation
```

## Files

- `imputation.ipynb`: scientific question, methods, results and limitations.
- `data/` and/or `results/`: saved numerical evidence and provenance.
- `figures/`: report figures.
- `pipeline/`: analysis and figure-generation code.

Full analysis inputs and dependencies are documented in `INPUTS.md`. Raw expression,
model weights, embedding stores and downloaded resources are supplied separately.

## Interpretation

Native-vocabulary comparisons use different target universes. Correlation can be undefined for constant predictions; MSE is not a matched-target comparison.

For a new prepared cohort, run `python benchmarks/imputation/evaluate.py --help`.
This evaluator saves exact masks/predictions and masked-only per-sample metrics.
