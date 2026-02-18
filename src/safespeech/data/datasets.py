"""Dataset loading and preprocessing for SafeSpeech."""

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizer

from safespeech.data.preprocessing import (
    clean_text_for_mlm,
    convert_hasoc_task1_to_int,
    convert_label_to_int,
    preprocess_for_classification,
)
from safespeech.utils import get_logger

logger = get_logger("data.datasets")


def _read_tabular_file(path: str | Path) -> pd.DataFrame:
    """Read CSV/TSV/XLSX files into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported dataset file format: {path}")


def _normalize_columns(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
) -> pd.DataFrame:
    """
    Normalize source columns to standard `text` and `label`.
    """
    if text_column not in df.columns:
        raise ValueError(f"Text column '{text_column}' not found in columns: {list(df.columns)}")
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found in columns: {list(df.columns)}")
    out = df[[text_column, label_column]].copy()
    out = out.rename(columns={text_column: "text", label_column: "label"})
    out["text"] = out["text"].fillna("").astype(str)
    return out


def load_tabular_dataset(
    train_path: str | Path,
    test_path: str | Path,
    validation_path: str | Path | None = None,
    text_column: str = "text",
    label_column: str = "label",
) -> DatasetDict:
    """Load mixed tabular formats (csv/tsv/xlsx) and normalize columns."""
    train_df = _normalize_columns(_read_tabular_file(train_path), text_column, label_column)
    test_df = _normalize_columns(_read_tabular_file(test_path), text_column, label_column)
    train_df["label"] = train_df["label"].apply(convert_label_to_int)
    test_df["label"] = test_df["label"].apply(convert_label_to_int)

    dataset_dict = {
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "test": Dataset.from_pandas(test_df, preserve_index=False),
    }

    if validation_path:
        val_df = _normalize_columns(_read_tabular_file(validation_path), text_column, label_column)
        val_df["label"] = val_df["label"].apply(convert_label_to_int)
        dataset_dict["validation"] = Dataset.from_pandas(val_df, preserve_index=False)

    dataset = DatasetDict(dataset_dict)
    logger.info(f"Loaded tabular dataset with {len(dataset['train'])} train samples")
    return dataset


def load_hasoc_legacy_dataset(
    train_path: str | Path,
    test_path: str | Path,
) -> DatasetDict:
    """Compatibility loader for zip-style HASOC files."""
    train_raw = _read_tabular_file(train_path)
    test_raw = _read_tabular_file(test_path)

    train_df = _normalize_columns(train_raw, text_column="text", label_column="task_1")
    test_df = _normalize_columns(test_raw, text_column="text", label_column="task_1")
    train_df["label"] = train_df["label"].apply(convert_hasoc_task1_to_int)
    test_df["label"] = test_df["label"].apply(convert_hasoc_task1_to_int)

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df, preserve_index=False),
            "test": Dataset.from_pandas(test_df, preserve_index=False),
        }
    )


def load_csv_dataset(
    train_path: str | Path,
    test_path: str | Path,
    validation_path: str | Path | None = None,
    text_column: str = "text",
    label_column: str = "label",
) -> DatasetDict:
    """
    Load dataset from CSV files.

    Args:
        train_path: Path to training CSV file
        test_path: Path to test CSV file
        validation_path: Optional path to validation CSV file
        text_column: Name of the text column
        label_column: Name of the label column

    Returns:
        DatasetDict with train, test, and optionally validation splits
    """
    data_files = {
        "train": str(train_path),
        "test": str(test_path),
    }

    if validation_path:
        data_files["validation"] = str(validation_path)

    dataset = load_dataset("csv", data_files=data_files)

    if text_column != "text":
        dataset = dataset.rename_column(text_column, "text")
    if label_column != "label":
        dataset = dataset.rename_column(label_column, "label")

    logger.info(f"Loaded dataset with {len(dataset['train'])} train samples")

    return dataset


def preprocess_dataset_for_classification(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    text_column: str = "text",
    label_column: str = "label",
) -> DatasetDict:
    """
    Preprocess dataset for hate speech classification.

    Args:
        dataset: Raw dataset
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        text_column: Name of text column
        label_column: Name of label column

    Returns:
        Preprocessed and tokenized dataset
    """

    def preprocess_and_tokenize(examples):
        cleaned_texts = [preprocess_for_classification(text) for text in examples[text_column]]

        tokenized = tokenizer(
            cleaned_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )

        tokenized["labels"] = [convert_label_to_int(label) for label in examples[label_column]]

        return tokenized

    processed_dataset = dataset.map(
        preprocess_and_tokenize,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Preprocessing for classification",
    )

    processed_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    return processed_dataset


def preprocess_dataset_for_mlm(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    text_column: str = "text",
) -> DatasetDict:
    """
    Preprocess dataset for Masked Language Model training.

    Args:
        dataset: Raw dataset
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        text_column: Name of text column

    Returns:
        Preprocessed and tokenized dataset for MLM
    """

    def preprocess_and_tokenize(examples):
        cleaned_texts = [clean_text_for_mlm(text) for text in examples[text_column]]

        tokenized = tokenizer(
            cleaned_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )

        return tokenized

    processed_dataset = dataset.map(
        preprocess_and_tokenize,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Preprocessing for MLM",
    )

    return processed_dataset


def create_kfold_splits(
    dataset: Dataset,
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[Dataset, Dataset]]:
    """
    Create k-fold cross-validation splits.

    Args:
        dataset: Dataset to split
        n_folds: Number of folds
        seed: Random seed for reproducibility

    Returns:
        List of (train, validation) dataset tuples
    """
    dataset = dataset.shuffle(seed=seed)
    fold_size = len(dataset) // n_folds

    folds = []
    for i in range(n_folds):
        val_start = i * fold_size
        val_end = val_start + fold_size if i < n_folds - 1 else len(dataset)

        val_indices = list(range(val_start, val_end))
        train_indices = list(range(0, val_start)) + list(range(val_end, len(dataset)))

        train_fold = dataset.select(train_indices)
        val_fold = dataset.select(val_indices)

        folds.append((train_fold, val_fold))
        logger.info(f"Fold {i + 1}: train={len(train_fold)}, val={len(val_fold)}")

    return folds


class HateSpeechDataset:
    """Wrapper class for hate speech datasets."""

    SUPPORTED_DATASETS = {
        "hasoc-hindi": {
            "language": "hindi",
            "source": "hasoc",
        },
        "hasoc-marathi": {
            "language": "marathi",
            "source": "hasoc",
        },
        "macd-hindi": {
            "language": "hindi",
            "source": "macd",
        },
        "macd-tamil": {
            "language": "tamil",
            "source": "macd",
        },
        "macd-telugu": {
            "language": "telugu",
            "source": "macd",
        },
        "bd-shs-bengali": {
            "language": "bengali",
            "source": "bd-shs",
        },
    }

    def __init__(
        self,
        name: str,
        data_dir: str | Path,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
    ):
        """
        Initialize HateSpeechDataset.

        Args:
            name: Dataset name (e.g., "hasoc-hindi")
            data_dir: Base directory containing dataset files
            tokenizer: Tokenizer to use
            max_length: Maximum sequence length
        """
        if name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unknown dataset: {name}. Supported: {list(self.SUPPORTED_DATASETS.keys())}"
            )

        self.name = name
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.metadata = self.SUPPORTED_DATASETS[name]

        self._raw_dataset: DatasetDict | None = None
        self._processed_dataset: DatasetDict | None = None

    @property
    def language(self) -> str:
        """Get the language of this dataset."""
        return self.metadata["language"]

    def load(self) -> DatasetDict:
        """Load the raw dataset."""
        if self._raw_dataset is not None:
            return self._raw_dataset

        source = self.metadata["source"]
        lang = self.language

        train_path = self.data_dir / source / lang / "train.csv"
        test_path = self.data_dir / source / lang / "test.csv"
        val_path = self.data_dir / source / lang / "val.csv"

        if train_path.exists() and test_path.exists():
            self._raw_dataset = load_csv_dataset(
                train_path=train_path,
                test_path=test_path,
                validation_path=val_path if val_path.exists() else None,
            )
            return self._raw_dataset

        # Fallback adapter for legacy MACD repository layouts.
        if source == "macd":
            legacy_macd_roots = [
                self.data_dir / "MACD" / "dataset",
                self.data_dir / "MACD" / "dataset_80_10_10",
            ]
            for root in legacy_macd_roots:
                train_legacy = root / f"{lang}_train.csv"
                test_legacy = root / f"{lang}_test.csv"
                val_legacy = root / f"{lang}_val.csv"
                if train_legacy.exists() and test_legacy.exists():
                    logger.info(
                        "Using MACD legacy adapter with train=%s test=%s",
                        train_legacy,
                        test_legacy,
                    )
                    self._raw_dataset = load_csv_dataset(
                        train_path=train_legacy,
                        test_path=test_legacy,
                        validation_path=val_legacy if val_legacy.exists() else None,
                    )
                    return self._raw_dataset

        # Fallback adapter for contributor zip-style HASOC files.
        hasoc_train_candidates = [
            self.data_dir / "hasoc_2019.xlsx",
            self.data_dir / "english_dataset.tsv",
            self.data_dir / "hasoc" / "hasoc_2019.xlsx",
            self.data_dir / "Hate" / "english_dataset.tsv",
            self.data_dir / "HASOC2019" / "hindi" / "hindi_dataset" / "hindi_dataset.tsv",
            self.data_dir / "HASOC2019" / "english" / "english_dataset" / "english_dataset.tsv",
        ]
        hasoc_test_candidates = [
            self.data_dir / "hasoc2019_hi_test.tsv",
            self.data_dir / "hasoc2019_en_test-2919.tsv",
            self.data_dir / "hasoc" / "hasoc2019_hi_test.tsv",
            self.data_dir / "Hate" / "hasoc2019_en_test-2919.tsv",
            self.data_dir
            / "HASOC2019"
            / "hindi"
            / "hindi_dataset"
            / "hasoc2019_hi_test_gold_2919.tsv",
            self.data_dir
            / "HASOC2019"
            / "english"
            / "english_dataset"
            / "hasoc2019_en_test-2919.tsv",
        ]

        train_legacy = next((p for p in hasoc_train_candidates if p.exists()), None)
        test_legacy = next((p for p in hasoc_test_candidates if p.exists()), None)
        if train_legacy is not None and test_legacy is not None:
            logger.info(
                f"Using HASOC legacy adapter with train={train_legacy.name}, "
                f"test={test_legacy.name}"
            )
            self._raw_dataset = load_hasoc_legacy_dataset(
                train_path=train_legacy,
                test_path=test_legacy,
            )
            return self._raw_dataset

        raise FileNotFoundError(
            f"Could not locate dataset files for {self.name} under {self.data_dir}"
        )

    def get_processed(self) -> DatasetDict:
        """Get preprocessed and tokenized dataset."""
        if self._processed_dataset is not None:
            return self._processed_dataset

        raw = self.load()
        self._processed_dataset = preprocess_dataset_for_classification(
            raw,
            self.tokenizer,
            max_length=self.max_length,
        )

        return self._processed_dataset

    def get_kfold_splits(
        self,
        n_folds: int = 5,
        seed: int = 42,
    ) -> list[tuple[Dataset, Dataset]]:
        """Get k-fold cross-validation splits."""
        processed = self.get_processed()
        return create_kfold_splits(processed["train"], n_folds, seed)
