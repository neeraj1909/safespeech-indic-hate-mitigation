#!/usr/bin/env python3
"""Train MLM for hate mitigation (MHIM module)."""

import argparse
from pathlib import Path

from transformers import AutoModelForMaskedLM, AutoTokenizer

from safespeech.config import MLMTrainingConfig, get_model_name
from safespeech.data import (
    HateSpeechDataset,
    load_csv_dataset,
    preprocess_dataset_for_mlm,
)
from safespeech.training import set_seed, train_mlm
from safespeech.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Train SafeSpeech MLM")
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
        default="outputs/mlm",
        help="Output directory",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training batch size",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--mask-probability",
        type=float,
        default=0.15,
        help="MLM mask probability",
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
    logger.info(f"Training MLM on {args.dataset}")
    
    dataset_info = HateSpeechDataset.SUPPORTED_DATASETS[args.dataset]
    language = dataset_info["language"]
    
    use_multilingual = args.model == "multilingual"
    model_name = get_model_name(language, use_multilingual)
    logger.info(f"Using model: {model_name}")
    
    config = MLMTrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        mask_probability=args.mask_probability,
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
    
    raw_dataset = dataset_wrapper.load()
    
    mlm_dataset = preprocess_dataset_for_mlm(
        raw_dataset,
        tokenizer,
        max_length=config.max_seq_length,
    )
    
    logger.info("Loading MLM model")
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    output_dir = Path(args.output_dir) / args.dataset / args.model
    
    train_dataset = mlm_dataset["train"]
    eval_dataset = mlm_dataset.get("validation") or mlm_dataset.get("test")
    
    trainer = train_mlm(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config,
        output_dir=output_dir,
    )
    
    logger.info(f"MLM training complete! Model saved to {output_dir}")


if __name__ == "__main__":
    main()
