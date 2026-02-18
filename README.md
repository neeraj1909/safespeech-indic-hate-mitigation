# SafeSpeech

A three-module pipeline for hate intensity mitigation of social media texts in Indic languages.

## Overview

SafeSpeech is an implementation of the research paper:

> **SafeSpeech: a three-module pipeline for hate intensity mitigation of social media texts in Indic languages**
> 
> Ghosh, K., Singh, N.K., et al. (2024). Social Network Analysis and Mining, 14:245.

The system consists of three modules:

1. **MHSC (Hate Speech Classification)**: Classifies text as hate or non-hate using fine-tuned BERT models
2. **MHII (Hate Intensity Identification)**: Computes word-level hate intensity using Integrated Gradients
3. **MHIM (Hate Intensity Mitigation)**: Replaces high-intensity hate words using Masked Language Models

## Supported Languages

- Hindi
- Marathi
- Tamil
- Telugu
- Bengali

## Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/safespeech.git
cd safespeech

# Install with pip
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

### Using the Pipeline

```python
from safespeech import SafeSpeechPipeline

# Load from pretrained models
pipeline = SafeSpeechPipeline.from_pretrained(
    classifier_path="outputs/classifier/hasoc-hindi/multilingual/final/best_model",
    mlm_path="outputs/mlm/hasoc-hindi/multilingual/best_model",
)

# Process a text
result = pipeline("Some potentially hateful text here")

print(f"Input: {result.input_text}")
print(f"Is Hate: {result.is_hate}")
print(f"Output: {result.output_text}")

if result.attribution:
    print(f"Hate Words: {result.attribution.positive_words}")
```

### Training the Classifier

```bash
# Train on HASOC Hindi dataset
python scripts/train_classifier.py \
    --dataset hasoc-hindi \
    --data-dir data \
    --model multilingual \
    --epochs 10 \
    --cv-folds 5

# Train on MACD Tamil dataset with monolingual model
python scripts/train_classifier.py \
    --dataset macd-tamil \
    --model monolingual \
    --epochs 10
```

### Training the MLM

```bash
python scripts/train_mlm.py \
    --dataset hasoc-hindi \
    --model multilingual \
    --epochs 5
```

### Running the Pipeline

```bash
python scripts/run_pipeline.py \
    --input "Your text here" \
    --classifier-path outputs/classifier/hasoc-hindi/multilingual/final/best_model \
    --explain \
    --json
```

### Running Live Hindi Moderation API

```bash
python scripts/run_api.py \
    --classifier-path ./muril_supervised_hasoc2019_macd_hindi/final \
    --mlm-path ./mlm_muril/finetuned_google_muril_mlm \
    --device cpu \
    --port 8000
```

Then call:

```bash
curl -X POST http://localhost:8000/v1/moderate-hindi \
  -H "Content-Type: application/json" \
  -d '{"text":"यहां हिंदी वाक्य डालें"}'
```

### Checkpoint Storage

- Store large model checkpoints under `model_checkpoints/` (local-only, gitignored).
- Example:
  - `model_checkpoints/classifier/hasoc-hindi/best_model/`
  - `model_checkpoints/mlm/finetuned_google_muril_mlm/`

### Evaluation

```bash
python scripts/evaluate.py \
    --dataset hasoc-hindi \
    --classifier-path outputs/classifier/hasoc-hindi/multilingual/final/best_model
```

## Project Structure

```
safespeech/
├── configs/
│   └── config.yaml           # Configuration file
├── src/safespeech/
│   ├── config.py             # Configuration dataclasses
│   ├── data/
│   │   ├── datasets.py       # Dataset loading
│   │   └── preprocessing.py  # Text preprocessing
│   ├── models/
│   │   ├── classifier.py     # MHSC module
│   │   ├── explainer.py      # MHII module
│   │   └── mitigator.py      # MHIM module
│   ├── training/
│   │   ├── trainer.py        # Training utilities
│   │   └── metrics.py        # Evaluation metrics
│   ├── pipeline/
│   │   └── safespeech.py     # End-to-end pipeline
│   └── utils/
│       └── logging.py        # Logging utilities
├── scripts/
│   ├── train_classifier.py   # Train MHSC
│   ├── train_mlm.py          # Train MLM for MHIM
│   ├── run_pipeline.py       # Run pipeline
│   └── evaluate.py           # Evaluate pipeline
└── tests/                    # Unit tests
```

## Datasets

The system supports these datasets:

| Dataset | Language | Source |
|---------|----------|--------|
| HASOC-Hindi | Hindi | HASOC 2019 |
| HASOC-Marathi | Marathi | HASOC 2021 |
| MACD-Hindi | Hindi | ShareChat |
| MACD-Tamil | Tamil | ShareChat |
| MACD-Telugu | Telugu | ShareChat |
| BD-SHS-Bengali | Bengali | BD-SHS |

Place datasets in the `data/` directory following this structure:

```

SafeSpeech also supports legacy HASOC contributor files (TSV/XLSX) through the existing loader:
- `english_dataset.tsv` + `hasoc2019_en_test-2919.tsv`
- `hasoc_2019.xlsx` + `hasoc2019_hi_test.tsv`
data/
├── hasoc/
│   ├── hindi/
│   │   ├── train.csv
│   │   └── test.csv
│   └── marathi/
├── macd/
│   ├── hindi/
│   ├── tamil/
│   └── telugu/
└── bd_shs/
    └── bengali/
```

## Models

### Multilingual Model
- **google/muril-base-cased**: Pre-trained on 17 Indian languages

### Monolingual Models
- **l3cube-pune/hindi-bert-v2**: Hindi
- **l3cube-pune/marathi-roberta**: Marathi
- **l3cube-pune/tamil-bert**: Tamil
- **l3cube-pune/telugu-bert**: Telugu
- **l3cube-pune/bengali-bert**: Bengali

## Hyperparameters

### Classification Training
- Learning rate: 1e-5
- Batch size: 16
- Epochs: 10
- Early stopping patience: 10
- Optimizer: AdamW (beta1=0.9, beta2=0.999)

### MLM Training
- Learning rate: 1e-5
- Batch size: 8
- Epochs: 5
- Mask probability: 15%

### Mitigation
- Top-k ratio: 0.30 (30% of positive-attributed words)
- Max iterations: 5
- IG steps: 50
- IG token aggregation mode: `native` (default) or `legacy_hdir` for zip-compatible behavior

## Evaluation Metrics

- **Classification**: Precision, Recall, Macro-F1
- **Mitigation**: Success Rate, BERTScore

## Citation

```bibtex
@article{ghosh2024safespeech,
  title={SafeSpeech: a three-module pipeline for hate intensity mitigation of social media texts in Indic languages},
  author={Ghosh, Koyel and Singh, Neeraj Kumar and Mahapatra, Joy and Saha, Saptarshi and Senapati, Apurbalal and Garain, Utpal},
  journal={Social Network Analysis and Mining},
  volume={14},
  pages={245},
  year={2024},
  publisher={Springer}
}
```

## License

MIT License

## Authors

- Koyel Ghosh
- Neeraj Kumar Singh
- Joy Mahapatra
- Saptarshi Saha
- Apurbalal Senapati
- Utpal Garain

Indian Statistical Institute, Kolkata
