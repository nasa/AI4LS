# Portable imputation audit

Use `python benchmarks/imputation/evaluate.py --help`. Supply a prepared natural
log1p(TPM) NumPy matrix plus exact gene and sample JSON manifests. Each prediction
is evaluated only at masked positions. Results include per-sample, per-seed and
aggregate Pearson/Spearman/MSE, exact masks/predictions and provenance. Constant
predictions produce undefined correlation (NaN), not a forced zero.

`published_protocol.json` is the copied historical configuration: 1,000 TCGA
primary tumors; mask ratios 0.15/0.30/0.50/0.70/0.90/1.00; seeds 0/1/2. The portable
evaluator uses its own explicit sample-order RNG protocol and is NOT a drop-in
reproduction of the historical specimen-hashed masks or third-party model adapters.
Reproducing paper values additionally needs the exact approved sample manifest,
HGNC crosswalk, preprocessing denominator, comparator implementations/checkpoints,
and frozen predictions. These external assets are not redistributed or assumed
approved. Native-vocabulary results have different target universes and scales;
their MSE values do not establish a like-for-like cross-model comparison.

Optional training means must be per gene, derived from a separately declared
training cohort using the same preprocessing. Never compute a baseline from the
masked test truth. The evaluator saves unrounded values and does no model fitting.
