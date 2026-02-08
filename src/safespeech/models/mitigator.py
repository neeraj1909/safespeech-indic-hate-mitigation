"""MHIM: Hate Intensity Mitigation module using Masked Language Model."""

from dataclasses import dataclass

import torch
from bert_score import score as bert_score
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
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
        mlm_model_name_or_path: str | None = None,
        top_k_ratio: float = 0.30,
        max_iterations: int = 5,
        top_k_replacements: int = 10,
        device: str | None = None,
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

        self.mask_token = self.mlm_tokenizer.mask_token
        self.mask_token_id = self.mlm_tokenizer.mask_token_id
        if self.mask_token_id is None:
            raise ValueError("MLM tokenizer does not provide a mask token id")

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

        encoded = self.mlm_tokenizer(masked_text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.mlm_model(**encoded).logits[0]

        mask_positions = torch.where(encoded["input_ids"][0] == self.mask_token_id)[0]
        all_candidates: list[list[dict]] = []
        k = min(self.top_k_replacements, logits.size(-1))
        for pos in mask_positions.tolist():
            token_scores = torch.softmax(logits[pos], dim=-1)
            top_ids = torch.topk(token_scores, k=k).indices
            candidates = [
                {
                    "token": idx.item(),
                    "token_str": self.mlm_tokenizer.decode(
                        [idx.item()], skip_special_tokens=True
                    ).strip(),
                }
                for idx in top_ids
            ]
            all_candidates.append(candidates)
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
        masked_inputs: list[str] = []
        for word in words_to_replace:
            if word in original_text:
                masked_inputs.append(original_text.replace(word, self.mask_token, 1))

        if not masked_inputs:
            return []

        encoded = self.mlm_tokenizer(
            masked_inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        with torch.inference_mode():
            logits = self.mlm_model(**encoded).logits

        candidates: list[str] = []
        k = min(self.top_k_replacements, logits.size(-1))
        for idx, masked_text in enumerate(masked_inputs):
            input_ids = encoded["input_ids"][idx]
            mask_positions = torch.where(input_ids == self.mask_token_id)[0]
            if len(mask_positions) == 0:
                continue
            mask_position = mask_positions[0].item()
            token_scores = torch.softmax(logits[idx, mask_position], dim=-1)
            top_ids = torch.topk(token_scores, k=k).indices.tolist()
            for pred_id in top_ids:
                replacement = self.mlm_tokenizer.decode([pred_id], skip_special_tokens=True).strip()
                if not replacement:
                    continue
                candidate_text = masked_text.replace(self.mask_token, replacement, 1)
                candidates.append(candidate_text)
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
            _, _, f1_score = bert_score(
                candidates,
                [original_text] * len(candidates),
                lang="other",
                rescale_with_baseline=False,
                verbose=False,
            )
            best_idx = f1_score.argmax().item()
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
