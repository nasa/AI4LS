# BridgeRNA

**Local release candidate — NASA release authorization and licensing pending.**

BridgeRNA (BRIDGE in evaluation figures) is a bulk RNA-seq foundation model
developed at NASA Ames Research Center with support from NASA's Biological and
Physical Sciences Division. It learns gene representations and reconstructs
masked expression, providing sample embeddings for downstream research.

The initial release focuses on inference, imputation, sample embeddings and
downstream examples; full paper reproduction is outside its scope.

The source is packaged as a self-contained project within NASA AI4LS. Its layout
follows the separation of model code, examples, configuration and separately
hosted weights used by the [NASA–IBM Lunar Foundation Model](https://github.com/NASA-IMPACT/NASA-IBM-Lunar-Foundation-Model).
That project's license and release authorization do not apply automatically.

## Model architecture

The `r7hnr92k` checkpoint has **45,593,601 parameters**, 12 pre-normalized
Transformer layers, 512 hidden features, eight attention heads, and 2,048-wide
feed-forward blocks. Each of the **15,165 ordered genes** has a learned identity
vector. A sinusoidal continuous-expression encoding is added to it. The released
configuration uses PyTorch **dense scaled-dot-product attention** (Flash kernels
when supported), not the legacy linear Performer implementation. Its historical
Python class name is `ExpressionPerformer`.

A scalar output projection predicts each gene's natural `log1p(TPM)` value. The
sample representation is the mean of the final gene vectors (512 features).
The checkpoint has **no species embedding**. Mouse inputs are aligned through
one-to-one human orthologs using mouse-specific gene lengths for count conversion.
Original training metadata records 640,000 train and 160,000 validation samples,
15% masking and 20 epochs; those counts are not a new audit of study independence.

## Installation

Use a stable Python 3.10+ environment. A CUDA-capable PyTorch installation is
recommended for full-length inference; attention spans 15,165 genes. CPU inference
is supported but can be substantially slower. No separate flash-attn package is
required. Choose a PyTorch build appropriate for your hardware first.

From the AI4LS repository root:

```bash
python -m pip install -e ./BridgeRNA
```

Or inside this directory:

```bash
python -m pip install -e .
python -m pip install -e '.[dev,downstream]'  # optional tests/notebook/head fitting
python -c 'import bridgerna; print(bridgerna.__version__)'
```

`requirements.txt` installs this same project. Core runtime dependencies are
PyTorch, NumPy, pandas, SciPy and huggingface_hub. They replace the large development
environment snapshot; see `docs/VALIDATION.md` for actually tested versions. Lower
version bounds are compatibility intentions, not a completed version matrix.

## Repository structure

```text
BridgeRNA/
├── bridgerna/
│   ├── model/          # unchanged backbone; optional frozen-backbone predictor
│   ├── data/           # preprocessing, TPM arithmetic and compact gene resources
│   └── inference/      # local/HF loading, imputation, embeddings, optional Hallmark head
├── configs/            # architecture, preprocessing and historical training settings
├── examples/           # explicit synthetic API examples and CSV preprocessing
├── benchmarks/imputation/  # portable evaluator and historical protocol configuration
├── training/           # portable continued-training recipe; no automatic training
├── tests/              # input, checkpoint, masking, package and parity validation
└── docs/               # migration manifest, exclusions, validation and approval gates
```

No raw datasets, pretrained tensors, private caches, presentations or internal
scientific reports are bundled in the Git project. An `assets/` directory is not
created until approved assets exist.

## Pretrained weights and model loading

The intended model repository is
[`nasa-compbio/NASA-BridgeRNA-Foundation-Model`](https://huggingface.co/nasa-compbio/NASA-BridgeRNA-Foundation-Model).
**Availability and publication are pending.** This release does not assume that
repository is publicly accessible. Once published, pin its commit revision:

```python
from bridgerna import from_pretrained
model = from_pretrained(
    "nasa-compbio/NASA-BridgeRNA-Foundation-Model",
    revision="REPLACE_WITH_APPROVED_MODEL_COMMIT",
    device="cuda",
)
```

The loader uses `huggingface_hub.snapshot_download`, requests `model.pt`,
`config.json`, `canonical_genes.csv` and `preprocessing.json`, checks gene order,
and loads native PyTorch weights strictly. It does not use Transformers or
`trust_remote_code`. `torch.load(..., weights_only=True)` is used. Only load
artifacts whose source and hashes you trust.

For the same bundle staged locally, use its path instead:

```python
model = from_pretrained("/path/to/approved/local/bundle", device="cuda")
```

For an existing original training checkpoint and the release config:

```python
from bridgerna import load_model
model = load_model("/path/to/best_model.pt", "configs/bridgerna.json", device="cuda")
```

The loader accepts the original `model_state_dict` envelope or a state dictionary,
strips a DDP `module.` prefix and rejects incompatible keys. The future model
bundle contains model tensors only, without optimizer, scheduler or scaler state.

## Preprocessing and input requirements

Inputs are **samples × 15,165 genes in exact canonical order**, float32 natural
`log1p(TPM)`. Do not substitute CPM, logged counts, z-scores or log2 values. The
packaged `canonical_genes.csv` is authoritative: one-based `token_id` metadata
corresponds to zero-based tensor positions. Never sort the input independently.

```python
import pandas as pd
from bridgerna import prepare_expression, vocabulary
frame = pd.read_csv("samples_by_genes_tpm.csv", index_col=0)
x, audit = prepare_expression(frame, input_type="tpm", species="human")
assert x.shape[1] == len(vocabulary()) == 15165
print(audit["matched_canonical_genes"])
```

- Explicit input modes: `counts`, `tpm`, `log1p_tpm`. The last avoids a second log.
- For counts, use species-correct exon lengths in bp. TPM is length-normalized
  rate divided by total included rate, multiplied by one million.
- The generic helper normalizes over supplied genes with valid lengths **before**
  ortholog restriction; it does not claim to reproduce every historical cohort's
  normalization denominator. Declare and preserve that denominator in comparisons.
- Gene symbols or Ensembl IDs are selected explicitly (`gene_id_type`). Ensembl
  version suffixes are stripped. The supplied ortholog table covers one-to-one
  orthologs, not a universal identifier/alias crosswalk. Unknown IDs can be lost;
  inspect mapping losses and use an authoritative upstream crosswalk when needed.
- Mouse gene symbols remain species-correct during length normalization, then map
  to human ortholog symbols. No ad hoc species guessing or upper-casing of mouse
  symbols is performed.
- Missing canonical genes are zero-filled **and reported**. Zero-filling is not
  missing-value inference; use the returned missing-gene list to build an explicit
  imputation mask. Large coverage loss is a limitation, not a supported guarantee.
- Duplicate normalized IDs or ambiguous many-to-one mappings are rejected. Resolve
  transcript aggregation and aliases upstream. Empty, negative or nonfinite
  expression is rejected. An all-zero count sample has zero TPM by convention;
  it carries no biological expression information.

CLI preparation saves input audit, gene order and sample order:

```bash
python examples/preprocess.py samples_by_genes_tpm.csv --species human \
  --input-type tpm --output outputs/expression.npy
```

## Gene reconstruction and imputation

Mask tokens are exactly **−10**. Observed zero expression is not a missing token.
Construct a boolean mask in the same shape as `x`; do not renormalize after
masking. The model was trained at 15% masking; arbitrary missingness patterns,
high masking and new assays need validation.

```python
import numpy as np
from bridgerna import impute, predict
mask = np.zeros(x.shape, dtype=bool)
mask[:, 10:20] = True  # replace with your independently defined missing positions
completed = impute(model, x, mask, batch_size=1)
assert np.array_equal(completed[~mask], x[~mask])
masked = x.copy()
masked[mask] = -10
raw_reconstruction = predict(model, masked)
```

`impute` replaces only masked entries; `predict` returns all reconstructed entries.
Outputs remain unconstrained natural log1p-space predictions and may be negative.
No clipping or TPM renormalization is silently added. `expm1` converts the numeric
scale, but does not guarantee nonnegative, calibrated or sum-normalized TPM.

```bash
python examples/gene_imputation.py --bundle /path/to/local/bundle --device cuda
```

## Extracting learned representations

```python
from bridgerna import extract_embeddings
z = extract_embeddings(model, x, batch_size=1)  # [samples, 512]
z_unit = extract_embeddings(model, x, normalize=True)  # optional L2 normalization
```

```bash
python examples/extract_embeddings.py --bundle /path/to/local/bundle --device cuda
python examples/load_model.py --bundle /path/to/local/bundle --device cpu
```

These scripts use labelled synthetic inputs solely to demonstrate APIs. They are
not benchmark evidence. A zero-input embedding is a computational smoke test.

## Downstream predictions, Hallmark readout and continued training

`bridgerna.model.downstream.FrozenBackbonePredictor` adds a trainable linear head
and keeps the backbone frozen in evaluation mode. `examples/fine_tuning.py` runs
one synthetic head-training step; despite its name it does not fine-tune the
backbone. For real tasks, use independent study-level splits, appropriate labels,
training-only scaling and metrics suited to the endpoint.

```bash
python examples/fine_tuning.py --bundle /path/to/local/bundle --device cuda
```

An optional `score_hallmarks(z, head_path)` utility applies the existing frozen
GTEx-trained 512→50 ridge readout. The head is staged with weights outside Git.
Scores predict GTEx-standardized expression rank means; they are not pathway
probabilities, GSEA/ssGSEA enrichment scores, or direct biological activity
measurements. Mouse calibration and cross-species pathway equivalence are not
established by matching predicted profiles.

`training/masked_reconstruction.py --help` describes a portable continued-training
recipe with explicit disjoint study groups. It preserves the masked-position MSE
objective but does not reproduce the original distributed pretraining run, data
loader, learning-rate schedule or exact random masks. It is not launched during
installation or validation of this release candidate.

## Benchmark and evaluation

```bash
python benchmarks/imputation/evaluate.py --bundle /path/to/local/bundle \
  --matrix outputs/expression.npy --genes outputs/expression.genes.json \
  --samples outputs/expression.samples.json --output outputs/imputation_audit \
  --ratios 0.15 0.30 0.50 0.70 0.90 1.00 --seeds 0 1 2 --device cuda
```

This evaluator saves exact masks, predictions, per-sample Pearson/Spearman/MSE,
seed means, SD across seed means, defined-score counts and provenance. All metrics
use masked positions only. A separately supplied per-gene training mean is an
optional control. Constant predictions have undefined correlations, retained as
NaN. Do not compare MSE as a like-for-like model effect when vocabularies or
normalization scales differ.

The copied historical imputation config describes the paper-development protocol;
full paper reproduction additionally needs approved exact cohort manifests,
identifier crosswalks, original masks, comparator assets and data access. They
are not silently replaced by synthetic data. Other research pipelines are listed
in `docs/EXCLUSIONS.md`; this package does not claim to reproduce all paper figures.

Run tests with `python -m pytest`. Original/migrated checkpoint and preprocessing
parity results and any incomplete checks are recorded in `docs/VALIDATION.md`.

## Supported uses and limitations

Research uses include bulk RNA-seq sample representations, masked expression
reconstruction, frozen-backbone prediction and optional Hallmark-profile analysis.
The model is not established for clinical diagnosis, single-cell inference,
causal pathway inference, batch correction or arbitrary species. Source-training
exposure, study reuse, technical effects, assay shifts and gene coverage can affect
results. Retrieval similarity is not independent biological validation. Public
release preparation does not establish every research result as publication-ready.

## Citation

Author list and affiliations: [AUTHORS.md](AUTHORS.md).

Walter Alvarado, James Casaletto, Amanda Saravia-Butler, Jatin Chaudhary, Ana Uriarte-Acuna, Joshua Jang, Vikasni Kalahasthi, Abraham Guan, Brian Zhou, Minggang Li, Karen Meng, Ishanth Hombaiah, Sam Gebre, Jon Galazka. **BridgeRNA project; manuscript in preparation.**
[Manuscript title and public citation/DOI will be added when available.]
This project description is not a claim of a published paper.

## Acknowledgments

BridgeRNA was developed at **NASA Ames Research Center** with support from NASA's
**Biological and Physical Sciences Division (BPS)**.

## License and release status

**License approval is pending.** See `LICENSE`, `NOTICE` and
`docs/RELEASE_CHECKLIST.md`. No license, weight-distribution permission, software
release identifier or public-release authorization is assumed. The source,
weights, frozen head and annotation resources may require separate review.
