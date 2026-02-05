"""Tests for classifier module."""

import pytest
import torch


class TestHateSpeechClassifier:
    """Tests for HateSpeechClassifier class."""
    
    @pytest.mark.unit
    def test_preprocess_removes_urls(self):
        from safespeech.models.classifier import HateSpeechClassifier
        
        classifier = HateSpeechClassifier.__new__(HateSpeechClassifier)
        text = "Check http://example.com"
        result = classifier.preprocess(text)
        assert "http" not in result
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_predict_returns_correct_format(self):
        from safespeech.models.classifier import HateSpeechClassifier
        
        classifier = HateSpeechClassifier(
            model_name_or_path="bert-base-uncased",
            device="cpu",
        )
        
        result = classifier.predict("Hello world", return_probs=True)
        
        assert "predictions" in result
        assert "labels" in result
        assert "probabilities" in result
        assert result["predictions"] in [0, 1]
        assert result["labels"] in ["hate", "non-hate"]
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_batch_prediction(self):
        from safespeech.models.classifier import HateSpeechClassifier
        
        classifier = HateSpeechClassifier(
            model_name_or_path="bert-base-uncased",
            device="cpu",
        )
        
        texts = ["Hello", "World"]
        result = classifier.predict(texts)
        
        assert len(result["predictions"]) == 2
        assert len(result["labels"]) == 2


class TestCreateClassifierForTraining:
    """Tests for create_classifier_for_training function."""
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_returns_model_and_tokenizer(self):
        from safespeech.models.classifier import create_classifier_for_training
        
        model, tokenizer = create_classifier_for_training(
            "bert-base-uncased",
            num_labels=2,
        )
        
        assert model is not None
        assert tokenizer is not None
        assert model.config.num_labels == 2
