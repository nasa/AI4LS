# Benchmark validation

All **11 scientific report notebooks** executed successfully from the copied
saved evidence in clean kernels. No inference, model fitting or downloads were
needed. The release copies are executed; development notebooks were not edited.

- 225 Python source files compile successfully.
- 303 copied CSV tables checked against source numeric values (tolerance 1e-12).
- Full external-data pipeline recomputation was not run. Data/model requirements
  and optional third-party dependencies are documented in each INPUTS.md.
- Machine-specific paths in text/provenance are replaced by portable resource
  identifiers; source and final hashes are recorded in benchmark_source_manifest.csv.
- Figures regenerate from the included evidence. Fonts fall back when Arial is unavailable.

Detailed notebook, numerical-table and CLI status: benchmarks/validation.json.
CLI/import checks and source compilation do not establish scientific parity of
full recomputation. Missing data or optional dependencies are recorded, not
reported as successful runs.
