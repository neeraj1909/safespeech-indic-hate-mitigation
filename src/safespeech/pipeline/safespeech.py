"""SafeSpeech: End-to-end pipeline for hate intensity mitigation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from safespeech.config import SafeSpeechConfig
from safespeech.models.classifier import HateSpeechClassifier
from safespeech.models.explainer import AttributionResult, HateIntensityIdentifier
from safespeech.models.mitigator import HateIntensityMitigator, MitigationResult
from safespeech.utils import get_logger

logger = get_logger("pipeline")


@dataclass
class SafeSpeechResult:
    """Complete result from SafeSpeech pipeline."""
    
    input_text: str
    is_hate: bool
    classification_label: str
    classification_probability: float
    attribution: Optional[AttributionResult]
    mitigation: Optional[MitigationResult]
    output_text: str
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        result = {
            "input_text": self.input_text,
            "is_hate": self.is_hate,
            "classification_label": self.classification_label,
            "classification_probability": self.classification_probability,
            "output_text": self.output_text,
        }
        
        if self.attribution:
            result["attribution"] = {
                "words": self.attribution.words,
                "intensities": self.attribution.normalized_attributions,
                "hate_words": self.attribution.positive_words,
                "hate_intensity": self.attribution.hate_intensity,
            }
        
        if self.mitigation:
            result["mitigation"] = {
                "mitigated_text": self.mitigation.mitigated_text,
                "iterations": self.mitigation.iterations,
                "success": self.mitigation.success,
                "replacements": self.mitigation.replacements,
            }
        
        return result


class SafeSpeechPipeline:
    """
    SafeSpeech: A three-module pipeline for hate intensity mitigation.
    
    Modules:
        MHSC: Hate Speech Classification
        MHII: Hate Intensity Identification
        MHIM: Hate Intensity Mitigation
    
    Usage:
        ```python
        pipeline = SafeSpeechPipeline.from_pretrained("path/to/models")
        result = pipeline("Some potentially hateful text")
        print(result.output_text)
        ```
    """
    
    def __init__(
        self,
        classifier: HateSpeechClassifier,
        explainer: HateIntensityIdentifier,
        mitigator: HateIntensityMitigator,
        config: Optional[SafeSpeechConfig] = None,
    ):
        """
        Initialize SafeSpeech pipeline.
        
        Args:
            classifier: MHSC module
            explainer: MHII module
            mitigator: MHIM module
            config: Optional configuration
        """
        self.classifier = classifier
        self.explainer = explainer
        self.mitigator = mitigator
        self.config = config or SafeSpeechConfig()
        
        logger.info("SafeSpeech pipeline initialized")
    
    @classmethod
    def from_pretrained(
        cls,
        classifier_path: str | Path,
        mlm_path: Optional[str | Path] = None,
        config: Optional[SafeSpeechConfig] = None,
        device: Optional[str] = None,
    ) -> "SafeSpeechPipeline":
        """
        Load pipeline from pretrained models.
        
        Args:
            classifier_path: Path to trained classifier
            mlm_path: Path to trained MLM (uses classifier if None)
            config: Configuration
            device: Device to run on
        
        Returns:
            Initialized SafeSpeechPipeline
        """
        if config is None:
            config = SafeSpeechConfig()
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading classifier from {classifier_path}")
        classifier = HateSpeechClassifier(
            model_name_or_path=str(classifier_path),
            device=device,
        )
        
        logger.info("Initializing explainer")
        explainer = HateIntensityIdentifier(
            classifier=classifier,
            n_steps=config.integrated_gradients.n_steps,
        )
        
        if mlm_path is None:
            mlm_path = classifier_path
        
        logger.info(f"Loading mitigator from {mlm_path}")
        mitigator = HateIntensityMitigator(
            classifier=classifier,
            explainer=explainer,
            mlm_model_name_or_path=str(mlm_path),
            top_k_ratio=config.mitigation.top_k_ratio,
            max_iterations=config.mitigation.max_iterations,
            top_k_replacements=config.mitigation.top_k_replacements,
            device=device,
        )
        
        return cls(
            classifier=classifier,
            explainer=explainer,
            mitigator=mitigator,
            config=config,
        )
    
    @classmethod
    def from_huggingface(
        cls,
        model_name: str = "google/muril-base-cased",
        config: Optional[SafeSpeechConfig] = None,
        device: Optional[str] = None,
    ) -> "SafeSpeechPipeline":
        """
        Initialize pipeline with HuggingFace pretrained model.
        
        Note: The classifier needs to be fine-tuned before use.
        
        Args:
            model_name: HuggingFace model name
            config: Configuration
            device: Device to run on
        
        Returns:
            Initialized SafeSpeechPipeline
        """
        if config is None:
            config = SafeSpeechConfig()
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        classifier = HateSpeechClassifier(
            model_name_or_path=model_name,
            device=device,
        )
        
        explainer = HateIntensityIdentifier(
            classifier=classifier,
            n_steps=config.integrated_gradients.n_steps,
        )
        
        mitigator = HateIntensityMitigator(
            classifier=classifier,
            explainer=explainer,
            mlm_model_name_or_path=model_name,
            top_k_ratio=config.mitigation.top_k_ratio,
            max_iterations=config.mitigation.max_iterations,
            top_k_replacements=config.mitigation.top_k_replacements,
            device=device,
        )
        
        return cls(
            classifier=classifier,
            explainer=explainer,
            mitigator=mitigator,
            config=config,
        )
    
    def classify(
        self,
        text: str,
        return_probs: bool = True,
    ) -> dict:
        """
        Classify text as hate/non-hate.
        
        Args:
            text: Input text
            return_probs: Include probability scores
        
        Returns:
            Classification result
        """
        return self.classifier.predict(text, return_probs=return_probs)
    
    def explain(
        self,
        text: str,
    ) -> AttributionResult:
        """
        Get word-level hate intensity attributions.
        
        Args:
            text: Input text
        
        Returns:
            Attribution result with word intensities
        """
        return self.explainer.compute_attributions(text)
    
    def mitigate(
        self,
        text: str,
    ) -> MitigationResult:
        """
        Mitigate hate intensity in text.
        
        Args:
            text: Input hate text
        
        Returns:
            Mitigation result with transformed text
        """
        return self.mitigator.mitigate(text)
    
    def __call__(
        self,
        text: str,
        return_explanation: bool = True,
    ) -> SafeSpeechResult:
        """
        Run the full SafeSpeech pipeline.
        
        Steps:
            1. Classify text as hate/non-hate (MHSC)
            2. If hate, compute word-level attributions (MHII)
            3. Mitigate hate intensity by replacing hate words (MHIM)
        
        Args:
            text: Input text
            return_explanation: Include attribution details
        
        Returns:
            SafeSpeechResult with complete pipeline output
        """
        classification = self.classifier.predict(text, return_probs=True)
        is_hate = classification["predictions"] == 1
        
        if not is_hate:
            return SafeSpeechResult(
                input_text=text,
                is_hate=False,
                classification_label=classification["labels"],
                classification_probability=classification["hate_probability"],
                attribution=None,
                mitigation=None,
                output_text=text,
            )
        
        attribution = None
        if return_explanation:
            attribution = self.explainer.compute_attributions(text)
        
        mitigation = self.mitigator.mitigate(text)
        
        return SafeSpeechResult(
            input_text=text,
            is_hate=True,
            classification_label=classification["labels"],
            classification_probability=classification["hate_probability"],
            attribution=attribution,
            mitigation=mitigation,
            output_text=mitigation.mitigated_text,
        )
    
    def process_batch(
        self,
        texts: list[str],
        return_explanation: bool = False,
    ) -> list[SafeSpeechResult]:
        """
        Process a batch of texts.
        
        Args:
            texts: List of input texts
            return_explanation: Include attribution details
        
        Returns:
            List of SafeSpeechResult for each text
        """
        results = []
        for text in texts:
            result = self(text, return_explanation=return_explanation)
            results.append(result)
        return results
    
    def save(self, save_dir: str | Path) -> None:
        """
        Save pipeline models.
        
        Args:
            save_dir: Directory to save to
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        self.classifier.save(save_dir / "classifier")
        self.mitigator.mlm_model.save_pretrained(save_dir / "mlm")
        self.mitigator.mlm_tokenizer.save_pretrained(save_dir / "mlm")
        
        logger.info(f"Pipeline saved to {save_dir}")
