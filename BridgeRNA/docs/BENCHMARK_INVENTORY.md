# Evaluation selection

The source benchmark collection covers imputation, representation analysis,
tissue/cancer classification, cross-species epilepsy, Hallmark retrieval,
gene-function prediction, drug discovery/response and survival, among others.
Most pipelines resolve development-only cohorts, pretrained third-party models,
large cached arrays or agent worktree paths. Copying them wholesale would create
a package that appears reproducible but cannot run outside that environment.

This candidate includes:

- The unchanged shared masking/scoring/reconstruction helpers used by source benchmarks.
- A portable evaluator on an explicitly supplied cohort, with per-sample and seed
  results, masks/predictions and provenance. It does not recreate historical masks.
- The exact development imputation configuration as a protocol reference.
- Sample embeddings and a frozen-backbone task head as supported building blocks.
- A frozen Hallmark-head application utility; the head is in external model staging.
- Optional full-checkpoint parity tests against separately supplied original sources.

Not included or claimed reproduced: exact paper cohorts/manifests, all benchmark
figures, raw training/test data, comparator weights, expression-baseline statistics,
survival outcomes or metadata-derived disease labels. Those need explicit approved
release datasets and protocol-specific portable adapters before a full paper
reproduction can be promised. The evaluator and synthetic examples establish
software operation, not scientific performance.
