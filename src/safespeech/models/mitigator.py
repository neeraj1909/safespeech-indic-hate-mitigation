"""MHIM: Hate Intensity Mitigation module using Masked Language Model."""

from dataclasses import dataclass
from typing import Optional

import torch
from bert_score import score as bert_score
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    pipeline,
)

from safespeech.models.classifier import HateSpeechClassifier
from safespeech.models.explainer import HateIntensityIdentifier
from safespeech.utils import get_logger

logger = get_logger("models.mitigator")


@dataclass
class MitigationResult:
    """Result of hate intensity mitigation."""
    
    original_text: str
    mitigated_text: str
    iterations: int
    original_label: str
    final_label: str
    success: bool
    replacements: list[tuple[str, str]]


class HateIntensityMitigator:
    """
    Module for Hate Intensity Mitigation (MHIM).
    
    Uses a Masked Language Model to replace high-intensity hate words
    with benign alternatives, iterating until text is classified as non-hate.
    """
    
    def __init__(
        self,
        classifier: HateSpeechClassifier,
        explainer: HateIntensityIdentifier,
        mlm_model_name_or_path: Optional[str] = None,
        top_k_ratio: float = 0.30,
        max_iterations: int = 5,
        top_k_replacements: int = 10,
        device: Optional[str] = None,
    ):
        """
        Initialize the hate intensity mitigator.
        
        Args:
            classifier: Trained hate speech classifier
            explainer: Hate intensity identifier
            mlm_model_name_or_path: MLM model for word replacement
            top_k_ratio: Ratio of top hate words to replace
            max_iterations: Maximum mitigation iterations
            top_k_replacements: Number of replacement candidates to consider
            device: Device to run on
        """
        self.classifier = classifier
        self.explainer = explainer
        self.top_k_ratio = top_k_ratio
        self.max_iterations = max_iterations
        self.top_k_replacements = top_k_replacements
        
        if device is None:
            device = str(classifier.device)
        self.device = device
        
        if mlm_model_name_or_path is None:
            mlm_model_name_or_path = classifier.model_name
        
        logger.info(f"Loading MLM model from {mlm_model_name_or_path}")
        self.mlm_tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            mlm_model_name_or_path
        )
        self.mlm_model: PreTrainedModel = AutoModelForMaskedLM.from_pretrained(
            mlm_model_name_or_path
        )
        self.mlm_model.to(self.device)
        self.mlm_model.eval()
        
        self.fill_mask_pipeline = pipeline(
            "fill-mask",
            model=self.mlm_model,
            tokenizer=self.mlm_tokenizer,
            top_k=self.top_k_replacements,
            device=0 if "cuda" in self.device else -1,
        )
        
        self.mask_token = self.mlm_tokenizer.mask_token
        
        logger.info("HateIntensityMitigator initialized")
    
    def _get_mask_token(self) -> str:
        """Get the mask token for the MLM model."""
        return self.mask_token
    
    def _create_masked_text(
        self,
        text: str,
        words_to_mask: list[str],
    ) -> str:
        """
        Create masked version of text by replacing specified words.
        
        Args:
            text: Original text
            words_to_mask: Words to replace with [MASK]
        
        Returns:
            Text with words replaced by mask token
        """
        masked_text = text
        for word in words_to_mask:
            masked_text = masked_text.replace(word, self.mask_token, 1)
        
        return masked_text
    
    def _get_replacement_candidates(
        self,
        masked_text: str,
    ) -> list[list[dict]]:
        """
        Get replacement candidates for masked positions.
        
        Args:
            masked_text: Text with [MASK] tokens
        
        Returns:
            List of candidate replacements for each mask
        """
        mask_count = masked_text.count(self.mask_token)
        
        if mask_count == 0:
            return []
        
        if mask_count == 1:
            predictions = self.fill_mask_pipeline(masked_text)
            if isinstance(predictions, dict):
                predictions = [predictions]
            return [predictions]
        
        all_candidates = []
        temp_text = masked_text
        
        for i in range(mask_count):
            single_mask_text = temp_text.replace(
                self.mask_token,
                f"__TEMP_{i}__",
                1,
            )
            
            for j in range(i + 1, mask_count):
                single_mask_text = single_mask_text.replace(
                    self.mask_token,
                    "[UNK]",
                    1,
                )
            
            single_mask_text = single_mask_text.replace(f"__TEMP_{i}__", self.mask_token)
            
            try:
                predictions = self.fill_mask_pipeline(single_mask_text)
                if isinstance(predictions, dict):
                    predictions = [predictions]
                all_candidates.append(predictions)
            except Exception as e:
                logger.warning(f"Failed to get predictions for mask {i}: {e}")
                all_candidates.append([])
        
        return all_candidates
    
    def _generate_candidate_texts(
        self,
        original_text: str,
        words_to_replace: list[str],
    ) -> list[str]:
        """
        Generate candidate replacement texts.
        
        For each word to replace, get top-k candidates and create
        all possible combinations (limited for efficiency).
        """
        candidates = []
        
        for word in words_to_replace:
            masked_text = original_text.replace(word, self.mask_token, 1)
            
            try:
                predictions = self.fill_mask_pipeline(masked_text)
                if isinstance(predictions, dict):
                    predictions = [predictions]
                
                for pred in predictions[:self.top_k_replacements]:
                    candidate_text = pred["sequence"]
                    if isinstance(candidate_text, str):
                        candidate_text = candidate_text.replace(
                            self.mlm_tokenizer.cls_token, ""
                        ).replace(
                            self.mlm_tokenizer.sep_token, ""
                        ).strip()
                        candidates.append(candidate_text)
            except Exception as e:
                logger.warning(f"Failed to generate candidates for '{word}': {e}")
        
        return candidates
    
    def _select_best_candidate(
        self,
        original_text: str,
        candidates: list[str],
    ) -> str:
        """
        Select the best candidate using BERTScore.
        
        The candidate with the highest BERTScore F1 while being
        classified as non-hate is selected.
        
        Args:
            original_text: Original text
            candidates: List of candidate replacement texts
        
        Returns:
            Best candidate text
        """
        if not candidates:
            return original_text
        
        non_hate_candidates = []
        for candidate in candidates:
            prediction = self.classifier.predict(candidate)
            if prediction["predictions"] == 0:
                non_hate_candidates.append(candidate)
        
        if non_hate_candidates:
            candidates = non_hate_candidates
        
        try:
            P, R, F1 = bert_score(
                candidates,
                [original_text] * len(candidates),
                lang="other",
                rescale_with_baseline=False,
                verbose=False,
            )
            
            best_idx = F1.argmax().item()
            return candidates[best_idx]
        except Exception as e:
            logger.warning(f"BERTScore failed: {e}, returning first candidate")
            return candidates[0]
    
    def mitigate(
        self,
        text: str,
    ) -> MitigationResult:
        """
        Mitigate hate intensity in input text.
        
        Iteratively:
        1. Identify top-k hate words using Integrated Gradients
        2. Mask and replace those words using MLM
        3. Select best replacement using BERTScore
        4. Repeat until text is non-hate or max iterations reached
        
        Args:
            text: Input hate text
        
        Returns:
            MitigationResult with original and mitigated text
        """
        original_prediction = self.classifier.predict(text)
        original_label = original_prediction["labels"]
        
        if original_prediction["predictions"] == 0:
            return MitigationResult(
                original_text=text,
                mitigated_text=text,
                iterations=0,
                original_label=original_label,
                final_label=original_label,
                success=True,
                replacements=[],
            )
        
        current_text = text
        all_replacements = []
        
        for iteration in range(1, self.max_iterations + 1):
            logger.debug(f"Mitigation iteration {iteration}")
            
            hate_words, indices, intensities = self.explainer.get_top_hate_words(
                current_text,
                top_k_ratio=self.top_k_ratio,
            )
            
            if not hate_words:
                logger.debug("No hate words found to replace")
                break
            
            candidates = self._generate_candidate_texts(current_text, hate_words)
            
            if not candidates:
                logger.debug("No replacement candidates generated")
                break
            
            new_text = self._select_best_candidate(current_text, candidates)
            
            for old_word in hate_words:
                if old_word not in new_text:
                    all_replacements.append((old_word, "[replaced]"))
            
            current_text = new_text
            
            prediction = self.classifier.predict(current_text)
            if prediction["predictions"] == 0:
                logger.info(f"Mitigation successful after {iteration} iterations")
                return MitigationResult(
                    original_text=text,
                    mitigated_text=current_text,
                    iterations=iteration,
                    original_label=original_label,
                    final_label=prediction["labels"],
                    success=True,
                    replacements=all_replacements,
                )
        
        final_prediction = self.classifier.predict(current_text)
        
        return MitigationResult(
            original_text=text,
            mitigated_text=current_text,
            iterations=self.max_iterations,
            original_label=original_label,
            final_label=final_prediction["labels"],
            success=final_prediction["predictions"] == 0,
            replacements=all_replacements,
        )


def create_mlm_for_training(
    model_name: str,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Create MLM model and tokenizer for fine-tuning.
    
    Args:
        model_name: Pretrained model name
    
    Returns:
        Tuple of (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    return model, tokenizer
