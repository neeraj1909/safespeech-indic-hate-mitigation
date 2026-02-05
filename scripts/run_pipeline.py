#!/usr/bin/env python3
"""Run SafeSpeech pipeline on input text."""

import argparse
import json

from safespeech import SafeSpeechPipeline
from safespeech.config import SafeSpeechConfig
from safespeech.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Run SafeSpeech pipeline")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input text to process",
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
        help="Path to trained MLM (uses classifier path if not specified)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on (cuda/cpu)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum mitigation iterations",
    )
    parser.add_argument(
        "--top-k-ratio",
        type=float,
        default=0.30,
        help="Ratio of top hate words to replace",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Include word-level explanations",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON",
    )
    
    args = parser.parse_args()
    
    logger = setup_logging()
    
    config = SafeSpeechConfig()
    config.mitigation.max_iterations = args.max_iterations
    config.mitigation.top_k_ratio = args.top_k_ratio
    
    logger.info("Loading SafeSpeech pipeline")
    pipeline = SafeSpeechPipeline.from_pretrained(
        classifier_path=args.classifier_path,
        mlm_path=args.mlm_path,
        config=config,
        device=args.device,
    )
    
    logger.info(f"Processing: {args.input[:50]}...")
    result = pipeline(args.input, return_explanation=args.explain)
    
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"\n{'='*60}")
        print(f"Input: {result.input_text}")
        print(f"Classification: {result.classification_label}")
        print(f"Hate Probability: {result.classification_probability:.4f}")
        
        if result.is_hate:
            print(f"\n--- Mitigation ---")
            print(f"Output: {result.output_text}")
            print(f"Iterations: {result.mitigation.iterations}")
            print(f"Success: {result.mitigation.success}")
            
            if result.attribution and args.explain:
                print(f"\n--- Word Attributions ---")
                for word, intensity in zip(
                    result.attribution.words,
                    result.attribution.normalized_attributions,
                ):
                    marker = "*" if intensity > 0 else " "
                    print(f"  {marker} {word}: {intensity:.4f}")
        else:
            print(f"\nOutput: {result.output_text} (no mitigation needed)")
        
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
