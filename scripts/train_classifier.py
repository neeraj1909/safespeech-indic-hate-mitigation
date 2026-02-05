#!/usr/bin/env python3
"""Train hate speech classifier (MHSC module)."""

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from safespeech.config import ClassifierTrainingConfig, get_model_name
from safespeech.data import HateSpeechDataset, preprocess_dataset_for_classification
from safespeech.training import cross_validate_classifier, set_seed, train_classifier
from safespeech.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Train SafeSpeech classifier")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[
            "hasoc-hindi", "hasoc-marathi",
            "macd-hindi", "macd-tamil", "macd-telugu",
            "bd-shs-bengali",
        ],
        help="Dataset to train on",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Base data directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="multilingual",
        choices=["multilingual", "monolingual"],
        help="Model type to use",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/classifier",
        help="Output directory",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (0 to disable)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Use mixed precision training",
    )
    
    args = parser.parse_args()
    
    logger = setup_logging()
    logger.info(f"Training classifier on {args.dataset}")
    
    dataset_info = HateSpeechDataset.SUPPORTED_DATASETS[args.dataset]
    language = dataset_info["language"]
    
    use_multilingual = args.model == "multilingual"
    model_name = get_model_name(language, use_multilingual)
    logger.info(f"Using model: {model_name}")
    
    config = ClassifierTrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        fp16=args.fp16,
        seed=args.seed,
    )
    
    set_seed(config.seed)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    dataset_wrapper = HateSpeechDataset(
        name=args.dataset,
        data_dir=args.data_dir,
        tokenizer=tokenizer,
    )
    
    processed_dataset = dataset_wrapper.get_processed()
    
    output_dir = Path(args.output_dir) / args.dataset / args.model
    
    if args.cv_folds > 0:
        logger.info(f"Running {args.cv_folds}-fold cross-validation")
        folds = dataset_wrapper.get_kfold_splits(n_folds=args.cv_folds, seed=args.seed)
        
        cv_results = cross_validate_classifier(
            model_name=model_name,
            folds=folds,
            config=config,
            output_dir=output_dir / "cv",
        )
        
        logger.info(f"CV Results: {cv_results}")
    
    logger.info("Training final model on full training set")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    )
    
    train_dataset = processed_dataset["train"]
    eval_dataset = processed_dataset.get("validation") or processed_dataset.get("test")
    
    trainer = train_classifier(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config,
        output_dir=output_dir / "final",
    )
    
    if eval_dataset:
        eval_results = trainer.evaluate(eval_dataset)
        logger.info(f"Final evaluation: {eval_results}")
    
    logger.info(f"Training complete! Model saved to {output_dir / 'final'}")


if __name__ == "__main__":
    main()
