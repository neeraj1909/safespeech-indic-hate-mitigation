# Hate Zip Gap Report

## Scope
Comparison of contributor zip (`Hate.zip`) against current `safespeech` codebase with structure preserved.

## Mismatches

### Functional
- Classifier semantics mismatch:
  - Zip: softmax in model forward before training loss (`_HDIR_framework/hdir/model.py`).
  - Current: logits-based sequence classification (`src/safespeech/models/classifier.py`).
- Attribution aggregation mismatch:
  - Zip: custom subword index merge logic (`_HDIR_framework/hdir/hate_identification.py`).
  - Current: native `##` merge logic (`src/safespeech/models/explainer.py`).
- Mitigation generation mismatch:
  - Zip: direct MLM masked-token predictions (`_HDIR_framework/hdir/hate_reduction.py`).
  - Current: higher-level candidate generation with fill-mask behavior (`src/safespeech/models/mitigator.py`).

### Data and file formats
- Zip includes legacy HASOC tabular files in TSV/XLSX format.
- Current code expected normalized CSV train/test layout.
- Gap addressed by adding tabular adapter path in `src/safespeech/data/datasets.py`.

### Import placement
Existing import-placement violations (local imports in function scope):
- `src/safespeech/training/trainer.py`
- `src/safespeech/training/metrics.py`
- `scripts/evaluate.py`

### Reproducibility
- Deterministic controls were incomplete for training reproducibility.
- Added config-driven deterministic and cuDNN behavior controls.

### Checkpoint hygiene
- Large checkpoints should be isolated in `model_checkpoints/` and excluded from git.
