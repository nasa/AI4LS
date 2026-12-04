# Local validation

## Passed

- Editable build/install from the AI4LS root and BridgeRNA project directory.
- Native package imports and runtime dependency imports.
- Built wheel includes all four packaged annotation/vocabulary tables.
- Original checkpoint loading and model-only local Hugging Face bundle loading.
- 45,593,601 parameters; every migrated model tensor equals the original tensor.
- Full-length deterministic synthetic inputs, unmasked and 15% masked: migrated
  reconstruction, mean-pooled embeddings and independently extracted original
  training-class forward outputs have **maximum absolute difference 0.0**.
- Output shapes: reconstruction `[1, 15165]`, embeddings `[1, 512]`.
- Exact source TPM arithmetic on identical float32 inputs; canonical order and
  resource identity; explicit missingness and preservation of observed entries.
- 16 tests passed, including full model/input checks, Hub-loading contracts,
  GPU downstream-head device placement and benchmark resource resolution.
- Four runnable examples: loading, imputation, embeddings and one synthetic
  downstream head-training step, with no backbone gradients.
- CSV preprocessing and one-sample/one-seed/one-ratio portable evaluator smoke run.
- Quickstart notebook executed successfully from a clean kernel.
- CLI help for preprocessing, examples, evaluation and continued training.

`checkpoint_parity.json` records numerical results and checkpoint identity.
`source_manifest.csv` records original source hashes and adapted/copied destinations.
`release_inventory.csv` records the files and sizes at the time of this
validation; the standalone example scripts were subsequently removed.

## Environment and scope

Final checks use stable Python **3.11.18**, PyTorch **2.12.0+cu130** and NVIDIA
RTX 3090 GPUs. NumPy, pandas, SciPy and huggingface_hub versions are recorded in
`dependency_inventory.json`. A temporary environment outside both repositories
reuses installed scientific dependencies without changing the development env.
A fresh download/reinstallation of the complete CUDA dependency stack was not
performed. Declared lower dependency bounds and other operating systems/GPUs have
not been exhaustively tested.

An initial test on the development interpreter (Python 3.11.0rc1) needed missing
stdlib-method shims and failed in Torch optimizer initialization. It was replaced
by stable Python validation; **no compatibility shim is shipped or required in
the final stable-interpreter tests**. A new wrapper initially left the downstream
head on CPU; the real GPU example exposed it, it was corrected, and a GPU test
now verifies device inheritance. The first TPM comparison used different numeric
dtypes; the final comparison uses identical float32 inputs and matches exactly.

## Incomplete or intentionally not run

- No live download from the future Hugging Face repository: availability, approved
  files and immutable revision are not confirmed. Snapshot arguments and local
  bundle validation are tested without network access; hosted artifact access is
  still a publication-time check.
- No distributed pretraining, expensive benchmark recomputation or training on
  biological cohorts. The continued-training recipe is import/CLI validated only.
- All 11 benchmark reports execute from included evidence. Full pipeline
  recomputation requires external data/model assets and was not run. See
  BENCHMARK_VALIDATION.md and benchmarks/validation.json for detailed status.
- Synthetic tests verify software/numerical compatibility, not biological accuracy,
  clinical suitability or pretraining study independence.
- Apache-2.0 is selected for code, weights and the Hallmark head. The institutional
  release reference and public citation remain unrecorded. Annotation terms and
  provenance limits are documented in ANNOTATION_RESOURCES.md.

## Reproduce

```bash
python -m pip install -e '.[dev]'
python -m pytest
# Optional full-reference checks (weights/source remain outside this package):
BRIDGERNA_REFERENCE_SOURCE=/path/to/development/source \
BRIDGERNA_BUNDLE=/path/to/local/model/bundle \
BRIDGERNA_TEST_DEVICE=cuda:0 python -m pytest tests/test_checkpoint_parity.py
```

Without the two reference environment variables, the full-checkpoint parity tests
are explicitly skipped rather than reported as passed.
