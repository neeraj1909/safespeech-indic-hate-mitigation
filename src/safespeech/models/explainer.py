"""MHII: Hate Intensity Identification module using Integrated Gradients."""

import math
from dataclasses import dataclass

import torch
from captum.attr import LayerIntegratedGradients

from safespeech.models.classifier import HateSpeechClassifier
from safespeech.utils import get_logger

logger = get_logger("models.explainer")


@dataclass
class AttributionResult:
    """Result of attribution computation for a text."""

    text: str
    tokens: list[str]
    words: list[str]
    token_attributions: list[float]
    word_attributions: list[float]
    normalized_attributions: list[float]
    positive_indices: list[int]
    positive_words: list[str]
    positive_intensities: list[float]
    hate_intensity: float
    predicted_label: int


class HateIntensityIdentifier:
    """
    Module for Hate Intensity Identification (MHII).

    Uses Integrated Gradients to compute word-level hate intensity scores.
    Words with positive attribution contribute to hate classification.
    """

    def __init__(
        self,
        classifier: HateSpeechClassifier,
        n_steps: int = 50,
        token_aggregation_mode: str = "native",
    ):
        """
        Initialize the hate intensity identifier.

        Args:
            classifier: Trained hate speech classifier
            n_steps: Number of steps for Integrated Gradients approximation
        """
        self.classifier = classifier
        self.n_steps = n_steps
        self.token_aggregation_mode = token_aggregation_mode

        self.lig = LayerIntegratedGradients(
            self._forward_func,
            self.classifier.get_embedding_layer(),
        )

        logger.info(
            "Initialized HateIntensityIdentifier with "
            f"n_steps={n_steps}, mode={token_aggregation_mode}"
        )

    def _forward_func(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Forward function for Captum."""
        attention_mask = torch.ones(
            inputs_embeds.shape[:2],
            device=inputs_embeds.device,
            dtype=torch.long,
        )
        logits = self.classifier.forward_with_embeddings(
            inputs_embeds,
            attention_mask,
        )
        return logits

    def _create_baseline(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Create baseline input (padding tokens).

        The baseline is a sequence of padding tokens with the same length.
        This serves as the reference point for computing attributions.
        """
        pad_token_id = self.classifier.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = 0

        baseline = torch.full_like(input_ids, pad_token_id)
        return baseline

    def _aggregate_token_attributions(
        self,
        tokens: list[str],
        token_attributions: list[float],
    ) -> tuple[list[str], list[float]]:
        """
        Aggregate subword token attributions to word level.

        Subword tokens (starting with ##) are summed with their root word.
        Special tokens [CLS] and [SEP] are excluded from word-level results.
        """
        words = []
        word_attributions = []

        current_word = ""
        current_attribution = 0.0

        for token, attr in zip(tokens, token_attributions):
            if token in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"):
                continue

            if token.startswith("##"):
                current_word += token[2:]
                current_attribution += attr
            else:
                if current_word:
                    words.append(current_word)
                    word_attributions.append(current_attribution)
                current_word = token
                current_attribution = attr

        if current_word:
            words.append(current_word)
            word_attributions.append(current_attribution)

        return words, word_attributions

    def _legacy_hdir_token_to_word_index(self, tokens: list[str]) -> list[int]:
        """
        Zip-compatible subword-to-word mapping.
        """
        ret = []
        count = -1
        flag = 0
        for token in tokens:
            if token.startswith("##"):
                ret.append(count)
            elif token == "#":
                count += 1
                ret.append(count)
                flag = 1
            else:
                if flag:
                    ret.append(count)
                    flag = 0
                else:
                    count += 1
                    ret.append(count)
        return ret

    def _legacy_hdir_word_tokens(self, tokens: list[str]) -> list[str]:
        """
        Zip-compatible token stitching.
        """
        result: list[str] = []
        for token in tokens:
            if result and result[-1] == "#":
                if token == "#":
                    result.append(token)
                else:
                    prev_token = result.pop()
                    result.append(prev_token + token)
            elif token.startswith("##"):
                if result:
                    result[-1] = result[-1] + token[2:]
                else:
                    result.append(token[2:])
            else:
                result.append(token)
        return result

    def _legacy_hdir_aggregate(
        self,
        tokens: list[str],
        token_attributions: list[float],
    ) -> tuple[list[str], list[float]]:
        """
        Legacy aggregation path modeled after contributor zip implementation.
        """
        token_to_index = self._legacy_hdir_token_to_word_index(tokens)
        words = self._legacy_hdir_word_tokens(tokens)

        word_scores: list[float] = []
        last_seen = -1
        for idx, score in zip(token_to_index, token_attributions):
            if idx == last_seen and word_scores:
                word_scores[-1] += score
            else:
                last_seen = idx
                word_scores.append(score)

        filtered_words: list[str] = []
        filtered_scores: list[float] = []
        for word, score in zip(words, word_scores):
            if word in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"):
                continue
            filtered_words.append(word)
            filtered_scores.append(score)
        return filtered_words, filtered_scores

    def _normalize_attributions(
        self,
        attributions: list[float],
        predicted_label: int,
    ) -> list[float]:
        """
        Normalize attribution scores to lie on unit sphere.

        Following the paper's approach:
        1. Apply AND operation with predicted label
        2. Normalize to unit sphere using L2 norm

        Args:
            attributions: Raw word-level attribution scores
            predicted_label: Model's predicted class (0 or 1)

        Returns:
            Normalized attribution scores
        """
        if predicted_label == 0:
            corrected = [min(0, a) for a in attributions]
        else:
            corrected = attributions

        l2_norm = math.sqrt(sum(a**2 for a in corrected) + 1e-10)
        normalized = [a / l2_norm for a in corrected]

        return normalized

    def _compute_hate_intensity(
        self,
        normalized_attributions: list[float],
    ) -> float:
        """
        Compute overall hate intensity as spherical distance.

        The intensity is measured as the angle between the attribution vector
        and a reference point at (-1/sqrt(m), -1/sqrt(m), ...) on the unit sphere.
        """
        m = len(normalized_attributions)
        if m == 0:
            return 0.0

        ref_value = -1.0 / math.sqrt(m)
        reference = [ref_value] * m

        dot_product = sum(a * r for a, r in zip(normalized_attributions, reference))
        dot_product = max(-1.0, min(1.0, dot_product))

        intensity = math.acos(dot_product)

        return intensity

    def compute_attributions(
        self,
        text: str,
    ) -> AttributionResult:
        """
        Compute word-level hate intensity attributions for input text.

        Args:
            text: Input text (should be classified as hate)

        Returns:
            AttributionResult with word-level intensity scores
        """
        prediction = self.classifier.predict(text, return_probs=True)
        predicted_label = prediction["predictions"]

        inputs = self.classifier.tokenize(text)
        input_ids = inputs["input_ids"]

        baseline_ids = self._create_baseline(input_ids)

        embeddings = self.classifier.get_embedding_layer()
        input_embeds = embeddings(input_ids)
        baseline_embeds = embeddings(baseline_ids)

        attributions = self.lig.attribute(
            input_embeds,
            baselines=baseline_embeds,
            target=predicted_label,
            n_steps=self.n_steps,
            return_convergence_delta=False,
        )

        token_attributions = attributions.sum(dim=-1).squeeze(0)
        token_attributions = token_attributions.cpu().tolist()

        tokens = self.classifier.tokenizer.convert_ids_to_tokens(
            input_ids.squeeze(0).cpu().tolist()
        )

        if self.token_aggregation_mode == "legacy_hdir":
            words, word_attributions = self._legacy_hdir_aggregate(tokens, token_attributions)
        else:
            words, word_attributions = self._aggregate_token_attributions(
                tokens, token_attributions
            )

        normalized = self._normalize_attributions(word_attributions, predicted_label)

        positive_indices = [i for i, a in enumerate(normalized) if a > 0]
        positive_words = [words[i] for i in positive_indices]
        positive_intensities = [normalized[i] for i in positive_indices]

        hate_intensity = self._compute_hate_intensity(normalized)

        return AttributionResult(
            text=text,
            tokens=tokens,
            words=words,
            token_attributions=token_attributions,
            word_attributions=word_attributions,
            normalized_attributions=normalized,
            positive_indices=positive_indices,
            positive_words=positive_words,
            positive_intensities=positive_intensities,
            hate_intensity=hate_intensity,
            predicted_label=predicted_label,
        )

    def get_top_hate_words(
        self,
        text: str,
        top_k_ratio: float = 0.30,
    ) -> tuple[list[str], list[int], list[float]]:
        """
        Get the top hate words contributing to hate classification.

        Args:
            text: Input text
            top_k_ratio: Ratio of positive words to select (default 0.30)

        Returns:
            Tuple of (words, indices, intensities)
        """
        result = self.compute_attributions(text)

        if not result.positive_indices:
            return [], [], []

        sorted_pairs = sorted(
            zip(
                result.positive_indices,
                result.positive_words,
                result.positive_intensities,
            ),
            key=lambda x: x[2],
            reverse=True,
        )

        k = max(1, int(len(sorted_pairs) * top_k_ratio))
        top_k = sorted_pairs[:k]

        indices = [x[0] for x in top_k]
        words = [x[1] for x in top_k]
        intensities = [x[2] for x in top_k]

        return words, indices, intensities
