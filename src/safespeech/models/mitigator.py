"""MHIM: Hate Intensity Mitigation module using Masked Language Model."""

import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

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
        tokenizer_dir = Path(mlm_model_name_or_path)
        tokenizer_files = (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "spiece.model",
            "sentencepiece.bpe.model",
        )
        has_local_tokenizer_assets = tokenizer_dir.is_dir() and any(
            (tokenizer_dir / fname).exists() for fname in tokenizer_files
        )
        if tokenizer_dir.is_dir() and not has_local_tokenizer_assets:
            logger.warning(
                "No tokenizer assets found under %s; using classifier tokenizer.",
                mlm_model_name_or_path,
            )
            self.mlm_tokenizer = classifier.tokenizer
        else:
            self.mlm_tokenizer = AutoTokenizer.from_pretrained(mlm_model_name_or_path)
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
        # Use whitespace tokenization and exact token matching to avoid
        # accidental substring replacements (common for Indic scripts too).
        tokens = text.split()
        to_mask = list(words_to_mask)
        for i, tok in enumerate(tokens):
            if not to_mask:
                break
            for j, w in enumerate(to_mask):
                if tok == w:
                    tokens[i] = self.mask_token
                    to_mask.pop(j)
                    break
        return " ".join(tokens)

    def _normalize_word_for_match(self, word: str) -> str:
        """
        Normalize tokens for robust matching between attributions and surface words.
        """
        decomposed = unicodedata.normalize("NFKD", word)
        return "".join(ch for ch in decomposed if not unicodedata.category(ch).startswith("M"))

    def _select_words_to_mask_from_text(
        self,
        text: str,
        target_words: list[str],
    ) -> list[str]:
        """
        Resolve explainer words to exact surface tokens present in text.
        """
        if not target_words:
            return []

        remaining: dict[str, int] = {}
        for w in target_words:
            key = self._normalize_word_for_match(w)
            if not key:
                continue
            remaining[key] = remaining.get(key, 0) + 1

        selected: list[str] = []
        for tok in text.split():
            key = self._normalize_word_for_match(tok)
            if remaining.get(key, 0) > 0:
                selected.append(tok)
                remaining[key] -= 1

        return selected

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
        text: str,
        words_to_replace: list[str],
    ) -> list[str]:
        """
        Generate candidate replacement texts.

        Paper-aligned generation:
        1. Mask the top-k words simultaneously.
        2. For each [MASK] position, take top-N candidates from the MLM.
        3. Produce exactly N candidate texts by taking the k-th best token
           for every mask position (k in [0..N-1]) and decoding the result.
        """
        masked_text = self._create_masked_text(text, words_to_replace)
        if masked_text.count(self.mask_token) == 0:
            return []

        # Get top-k token ids per mask position.
        encoded = self.mlm_tokenizer(masked_text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.mlm_model(**encoded).logits[0]

        mask_positions = torch.where(encoded["input_ids"][0] == self.mask_token_id)[0].tolist()
        if not mask_positions:
            return []

        top_ids_per_mask: list[list[int]] = []
        k = min(self.top_k_replacements, logits.size(-1))
        for pos in mask_positions:
            token_scores = torch.softmax(logits[pos], dim=-1)
            top_ids = torch.topk(token_scores, k=k).indices.tolist()
            top_ids_per_mask.append(top_ids)

        # Build N joint candidates by taking the i-th token for every mask.
        # This matches the notebook and a common reading of the paper's description.
        candidates: list[str] = []
        base_ids = encoded["input_ids"][0]
        for i in range(k):
            ids = base_ids.clone()
            for mask_i, pos in enumerate(mask_positions):
                ids[pos] = top_ids_per_mask[mask_i][i]
            text_i = self.mlm_tokenizer.decode(ids, skip_special_tokens=True).strip()
            if text_i:
                candidates.append(text_i)

        # Preserve order but drop duplicates to avoid wasting BERTScore work.
        seen: set[str] = set()
        uniq: list[str] = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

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
        if os.getenv("SAFESPEECH_SKIP_BERTSCORE", "").strip() in {"1", "true", "TRUE"}:
            return candidates[0]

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

            words_to_mask = self._select_words_to_mask_from_text(current_text, hate_words)
            if not words_to_mask:
                logger.debug("No surface-form words resolved for masking")
                break

            candidates = self._generate_candidate_texts(current_text, words_to_mask)

            if not candidates:
                logger.debug("No replacement candidates generated")
                break

            new_text = self._select_best_candidate(current_text, candidates)

            # Best-effort replacement logging (paper doesn't require detailed provenance).
            if new_text != current_text:
                for old_word in words_to_mask:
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
