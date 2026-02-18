#!/usr/bin/env python3
"""Evaluate SafeSpeech pipeline."""

import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

from safespeech import SafeSpeechPipeline
from safespeech.data import HateSpeechDataset
from safespeech.training import (
    compute_classification_metrics,
    compute_mitigation_metrics,
)
from safespeech.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Evaluate SafeSpeech")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[
            "hasoc-hindi",
            "hasoc-marathi",
            "macd-hindi",
            "macd-tamil",
            "macd-telugu",
            "bd-shs-bengali",
        ],
        help="Dataset to evaluate on",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Base data directory",
    )
    parser.add_argument(
        "--classifier-path",
        type=str,
        required=True,
        help="Path to trained classifier",
    )
    parser.add_argument(
        "--mlm-path",
        type=str,
        default=None,
        help="Path to trained MLM",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to evaluate (for testing)",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Skip BERTScore calculations for faster benchmarking",
    )

    args = parser.parse_args()

    logger = setup_logging()
    logger.info(f"Evaluating on {args.dataset}")
    if args.skip_bertscore:
        os.environ["SAFESPEECH_SKIP_BERTSCORE"] = "1"
        logger.info("BERTScore disabled via --skip-bertscore")

    tokenizer = AutoTokenizer.from_pretrained(args.classifier_path)
    dataset_wrapper = HateSpeechDataset(
        name=args.dataset,
        data_dir=args.data_dir,
        tokenizer=tokenizer,
    )
    raw_dataset = dataset_wrapper.load()
    test_data = raw_dataset["test"]

    if args.max_samples:
        test_data = test_data.select(range(min(args.max_samples, len(test_data))))

    logger.info("Loading pipeline")
    pipeline = SafeSpeechPipeline.from_pretrained(
        classifier_path=args.classifier_path,
        mlm_path=args.mlm_path,
        device=args.device,
    )

    logger.info("Evaluating classification")
    predictions = []
    labels = []

    for sample in tqdm(test_data, desc="Classification"):
        result = pipeline.classify(sample["text"])
        predictions.append(result["predictions"])
        labels.append(sample["label"])

    cls_metrics = compute_classification_metrics(predictions, labels)
    logger.info(f"Classification metrics: {cls_metrics}")

    logger.info("Evaluating mitigation")
    original_texts = []
    mitigated_texts = []
    original_labels = []
    mitigated_labels = []

    hate_samples = [s for s in test_data if s["label"] == 1]
    if args.max_samples:
        hate_samples = hate_samples[: min(args.max_samples, len(hate_samples))]

    for sample in tqdm(hate_samples, desc="Mitigation"):
        result = pipeline(sample["text"], return_explanation=False)
        original_texts.append(sample["text"])
        mitigated_texts.append(result.output_text)
        original_labels.append(1)

        mit_prediction = pipeline.classify(result.output_text)
        mitigated_labels.append(mit_prediction["predictions"])

    mit_metrics = compute_mitigation_metrics(
        original_labels=original_labels,
        mitigated_labels=mitigated_labels,
        original_texts=original_texts,
        mitigated_texts=mitigated_texts,
        include_bertscore=not args.skip_bertscore,
    )
    logger.info(f"Mitigation metrics: {mit_metrics}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {
        "dataset": args.dataset,
        "classification": cls_metrics,
        "mitigation": mit_metrics,
    }

    with open(output_dir / f"{args.dataset}_results.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    logger.info(f"Results saved to {output_dir / f'{args.dataset}_results.json'}")

    print("\n" + "=" * 60)
    print(f"Dataset: {args.dataset}")
    print("=" * 60)
    print("\nClassification Metrics:")
    print(f"  Accuracy:  {cls_metrics['accuracy']:.4f}")
    print(f"  Precision: {cls_metrics['precision']:.4f}")
    print(f"  Recall:    {cls_metrics['recall']:.4f}")
    print(f"  Macro-F1:  {cls_metrics['f1']:.4f}")
    print("\nMitigation Metrics:")
    print(f"  Success Rate: {mit_metrics['mitigation_success_rate']:.4f}")
    print(f"  BERTScore F1: {mit_metrics['bertscore_f1']:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
