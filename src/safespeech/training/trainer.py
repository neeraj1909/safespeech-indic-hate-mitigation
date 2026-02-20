"""Training utilities for SafeSpeech models."""

import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from safespeech.config import ClassifierTrainingConfig, MLMTrainingConfig
from safespeech.training.metrics import compute_metrics_for_trainer
from safespeech.utils import get_logger

logger = get_logger("training.trainer")


def set_seed(
    seed: int,
    deterministic: bool = False,
    cudnn_benchmark: bool = True,
) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = cudnn_benchmark


def train_classifier(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset | None = None,
    config: ClassifierTrainingConfig | None = None,
    output_dir: str | Path = "outputs/classifier",
) -> Trainer:
    """
    Train hate speech classifier using HuggingFace Trainer.

    Args:
        model: Model to train
        tokenizer: Tokenizer for the model
        train_dataset: Training dataset (preprocessed)
        eval_dataset: Optional evaluation dataset
        config: Training configuration
        output_dir: Directory to save outputs

    Returns:
        Trained Trainer instance
    """
    if config is None:
        config = ClassifierTrainingConfig()

    set_seed(
        config.seed,
        deterministic=config.deterministic,
        cudnn_benchmark=config.cudnn_benchmark,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        learning_rate=config.learning_rate,
        fp16=config.fp16 and torch.cuda.is_available(),
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        evaluation_strategy="epoch" if eval_dataset else "no",
        save_strategy="epoch",
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="f1" if eval_dataset else None,
        greater_is_better=True,
        logging_dir=str(output_dir / "logs"),
        logging_steps=100,
        save_total_limit=2,
        seed=config.seed,
        dataloader_pin_memory=config.dataloader_pin_memory,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_persistent_workers=(
            config.dataloader_persistent_workers and config.dataloader_num_workers > 0
        ),
        full_determinism=config.deterministic,
        report_to="none",
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
    )

    callbacks = []
    if eval_dataset and config.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience,
            )
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_for_trainer,
        callbacks=callbacks,
    )

    logger.info("Starting classifier training")
    trainer.train()

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    logger.info(f"Training complete. Model saved to {output_dir / 'best_model'}")

    return trainer


def train_mlm(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset | None = None,
    config: MLMTrainingConfig | None = None,
    output_dir: str | Path = "outputs/mlm",
) -> Trainer:
    """
    Fine-tune MLM for word replacement.

    Args:
        model: MLM model to train
        tokenizer: Tokenizer for the model
        train_dataset: Training dataset (preprocessed for MLM)
        eval_dataset: Optional evaluation dataset
        config: Training configuration
        output_dir: Directory to save outputs

    Returns:
        Trained Trainer instance
    """
    if config is None:
        config = MLMTrainingConfig()

    set_seed(
        config.seed,
        deterministic=config.deterministic,
        cudnn_benchmark=config.cudnn_benchmark,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        warmup_steps=0,
        weight_decay=0.01,
        learning_rate=config.learning_rate,
        fp16=config.fp16 and torch.cuda.is_available(),
        evaluation_strategy="epoch" if eval_dataset else "no",
        save_strategy="epoch",
        logging_dir=str(output_dir / "logs"),
        logging_steps=100,
        save_total_limit=2,
        seed=config.seed,
        dataloader_pin_memory=config.dataloader_pin_memory,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_persistent_workers=(
            config.dataloader_persistent_workers and config.dataloader_num_workers > 0
        ),
        full_determinism=config.deterministic,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config.mask_probability,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    logger.info("Starting MLM training")
    trainer.train()

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    logger.info(f"MLM training complete. Model saved to {output_dir / 'best_model'}")

    return trainer


def cross_validate_classifier(
    model_name: str,
    folds: list[tuple[Dataset, Dataset]],
    config: ClassifierTrainingConfig | None = None,
    output_dir: str | Path = "outputs/cv",
) -> dict[str, float]:
    """
    Perform k-fold cross-validation for classifier.

    Args:
        model_name: Pretrained model name
        folds: List of (train, val) dataset tuples
        config: Training configuration
        output_dir: Base output directory

    Returns:
        Dictionary with averaged metrics across folds
    """
    if config is None:
        config = ClassifierTrainingConfig()

    output_dir = Path(output_dir)
    all_metrics = []

    for fold_idx, (train_fold, val_fold) in enumerate(folds):
        logger.info(f"Training fold {fold_idx + 1}/{len(folds)}")

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        fold_output = output_dir / f"fold_{fold_idx}"

        trainer = train_classifier(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_fold,
            eval_dataset=val_fold,
            config=config,
            output_dir=fold_output,
        )

        eval_results = trainer.evaluate()
        all_metrics.append(eval_results)

        del model
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        avg_metrics[f"{key}_mean"] = np.mean(values)
        avg_metrics[f"{key}_std"] = np.std(values)

    logger.info(f"Cross-validation results: {avg_metrics}")

    return avg_metrics
