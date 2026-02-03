"""MHSC: Hate Speech Classification module."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from safespeech.data.preprocessing import preprocess_for_classification
from safespeech.utils import get_logger

logger = get_logger("models.classifier")


class HateSpeechClassifier:
    """
    Module for Hate Speech Classification (MHSC).
    
    This module classifies input text as either hate (1) or non-hate (0)
    using fine-tuned BERT-based models.
    """
    
    def __init__(
        self,
        model_name_or_path: str,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        """
        Initialize the hate speech classifier.
        
        Args:
            model_name_or_path: Pretrained model name or path to saved model
            device: Device to run inference on (cuda/cpu)
            max_length: Maximum sequence length for tokenization
        """
        self.model_name = model_name_or_path
        self.max_length = max_length
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        
        logger.info(f"Loading classifier from {model_name_or_path}")
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path
        )
        self.model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            num_labels=2,
        )
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Classifier loaded on {self.device}")
    
    def preprocess(self, text: str) -> str:
        """Preprocess text before tokenization."""
        return preprocess_for_classification(text)
    
    def tokenize(
        self,
        text: str | list[str],
    ) -> dict[str, torch.Tensor]:
        """
        Tokenize input text.
        
        Args:
            text: Single text or list of texts
        
        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        if isinstance(text, str):
            text = [text]
        
        cleaned = [self.preprocess(t) for t in text]
        
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        return {k: v.to(self.device) for k, v in encoded.items()}
    
    @torch.no_grad()
    def predict(
        self,
        text: str | list[str],
        return_probs: bool = False,
    ) -> dict:
        """
        Predict hate/non-hate label for input text.
        
        Args:
            text: Single text or list of texts
            return_probs: Whether to return probability scores
        
        Returns:
            Dictionary with predictions and optionally probabilities
        """
        was_single = isinstance(text, str)
        if was_single:
            text = [text]
        
        inputs = self.tokenize(text)
        outputs = self.model(**inputs)
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)
        
        result = {
            "predictions": predictions.cpu().tolist(),
            "labels": ["hate" if p == 1 else "non-hate" for p in predictions],
        }
        
        if return_probs:
            result["probabilities"] = probs.cpu().tolist()
            result["hate_probability"] = probs[:, 1].cpu().tolist()
        
        if was_single:
            result = {k: v[0] if isinstance(v, list) else v for k, v in result.items()}
        
        return result
    
    def is_hate(self, text: str) -> bool:
        """Check if text is classified as hate speech."""
        result = self.predict(text)
        return result["predictions"] == 1
    
    def get_embedding_layer(self) -> nn.Module:
        """Get the embedding layer for Integrated Gradients."""
        return self.model.get_input_embeddings()
    
    def forward_with_embeddings(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass using embeddings directly.
        
        This is used by Integrated Gradients to compute attributions.
        
        Args:
            embeddings: Input embeddings tensor
            attention_mask: Attention mask tensor
        
        Returns:
            Logits tensor
        """
        outputs = self.model(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
        )
        return outputs.logits
    
    def save(self, save_path: str | Path) -> None:
        """Save model and tokenizer to disk."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
    
    @classmethod
    def load(
        cls,
        load_path: str | Path,
        device: Optional[str] = None,
    ) -> "HateSpeechClassifier":
        """Load model from disk."""
        return cls(model_name_or_path=str(load_path), device=device)


def create_classifier_for_training(
    model_name: str,
    num_labels: int = 2,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Create model and tokenizer for training.
    
    Args:
        model_name: Pretrained model name
        num_labels: Number of classification labels
    
    Returns:
        Tuple of (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
    
    return model, tokenizer
