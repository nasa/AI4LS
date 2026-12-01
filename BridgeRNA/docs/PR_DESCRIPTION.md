# Proposed title

Add BridgeRNA inference and downstream research package

# Proposed description

Add BridgeRNA as a self-contained Python project under `BridgeRNA/`, preserving
other AI4LS projects. Remove the obsolete BIOFM project as explicitly requested
by the project lead. The package loads the native frozen PyTorch checkpoint,
prepares explicit species-aware gene inputs, reconstructs masked expression,
extracts sample embeddings and supports frozen-backbone prediction heads.

Includes installation metadata, downloadable-weight loading for the planned
Hugging Face bundle, synthetic examples/notebook, a portable imputation evaluator,
a continued-training recipe, source migration manifests, supplied authors and release review docs.
Includes the benchmark reports, saved evidence and analysis pipelines; large
external inputs are documented separately.
Weights and optimizer states are not included in Git. Historical cohort data,
worktree caches, third-party model trees and unapproved figures/reports are excluded.

Validation: see `docs/VALIDATION.md` for installation, test, checkpoint parity,
preprocessing, example and notebook results, plus remaining limitations. Local
validation does not reproduce all published or manuscript benchmark experiments.

**Record the applicable institutional release coverage through the existing NASA
workflow before the official release.** Source code, weights
and the frozen Hallmark head use Apache-2.0. Third-party annotation terms remain
with their original providers.

# Commands after approval

Run from the AI4LS repository root. Review only this project's proposed additions;
there may be unrelated pre-existing local edits elsewhere in the checkout.

```bash
git switch bridgerna-release
git status --short
git add -- BridgeRNA
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
# Confirm staged paths include only BridgeRNA and the authorized BIOFM removal.
git commit -m "Add BridgeRNA release package"
git push -u origin bridgerna-release
gh pr create --repo nasa/AI4LS --base main --head bridgerna-release \
  --title "Add BridgeRNA inference and downstream research package" \
  --body-file BridgeRNA/docs/PR_DESCRIPTION.md
```

Use an edited copy of this description as the final PR body; omit this commands
section and replace pending validation/approval statements with verified status.
