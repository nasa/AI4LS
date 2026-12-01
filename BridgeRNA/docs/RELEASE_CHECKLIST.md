# Release decisions and existing workflow

## Decisions recorded

- [x] Scope: inference, imputation, embeddings, downstream examples and the benchmark suite.
- [x] Keep exact model behavior and checkpoint compatibility; numerical parity validated.
- [x] Keep weights outside Git in a separate local Hugging Face staging directory.
- [x] Include compact vocabulary, ortholog and length resources with source
  provenance and original terms documented in ANNOTATION_RESOURCES.md.
- [x] Use Apache-2.0 for source code, backbone weights and the frozen Hallmark
  head, as directed by the project lead.
- [x] Use the author order and affiliations supplied by the project lead (AUTHORS.md).
- [x] Funding confirmed by the project lead: NASA's Biological and Physical
  Sciences Division (BPS); development at NASA Ames Research Center.
- [x] Stable Python 3.11.18 / RTX 3090 validation completed; see VALIDATION.md.

## Confirm through the existing model-release workflow

These are fields to resolve through the same responsible release process used
for the other models, not new independent approval gates invented for BridgeRNA.
Existing approvals can be cited if the release owner confirms their coverage.

- [ ] Record the applicable NASA authorization/identifier and coverage of this
  source release, model weights and optional frozen Hallmark head.
- [x] Record Apache-2.0 weight/head terms and retain third-party attribution
  separately from the BridgeRNA license.
- [x] Document Ensembl/GENCODE access terms and attribution. Exact annotation
  release identifiers remain limited by the available source provenance.
- [x] Git branch push authorized by the project lead.
- [ ] PR creation and Hugging Face upload require separate explicit instructions.

## Documentation and deployment follow-ups

- Add the manuscript title/public citation/DOI when available; no published paper
  reference is invented. Award identifiers may be added if desired.
- After approved model upload, validate live Hub access and pin the final revision.
- Other dependency versions, platforms and GPUs are not exhaustively validated.

Benchmark reports, saved evidence and analysis pipelines are included. Full
recomputation additionally requires the separately supplied data/model assets.
No automatic push, PR, merge or upload is authorized by these local preparations.
