"""Dataset loading and preprocessing for SafeSpeech."""

from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizer

from safespeech.data.preprocessing import (
    clean_text_for_mlm,
    convert_label_to_int,
    preprocess_for_classification,
)
from safespeech.utils import get_logger

logger = get_logger("data.datasets")


def load_csv_dataset(
    train_path: str | Path,
    test_path: str | Path,
    validation_path: Optional[str | Path] = None,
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
        cleaned_texts = [
            preprocess_for_classification(text) 
            for text in examples[text_column]
        ]
        
        tokenized = tokenizer(
            cleaned_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )
        
        tokenized["labels"] = [
            convert_label_to_int(label) 
            for label in examples[label_column]
        ]
        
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
        cleaned_texts = [
            clean_text_for_mlm(text) 
            for text in examples[text_column]
        ]
        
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
        logger.info(f"Fold {i+1}: train={len(train_fold)}, val={len(val_fold)}")
    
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
                f"Unknown dataset: {name}. "
                f"Supported: {list(self.SUPPORTED_DATASETS.keys())}"
            )
        
        self.name = name
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.metadata = self.SUPPORTED_DATASETS[name]
        
        self._raw_dataset: Optional[DatasetDict] = None
        self._processed_dataset: Optional[DatasetDict] = None
    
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
        
        self._raw_dataset = load_csv_dataset(
            train_path=train_path,
            test_path=test_path,
            validation_path=val_path if val_path.exists() else None,
        )
        
        return self._raw_dataset
    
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
