"""Tests for training metrics."""

import numpy as np
import pytest

from safespeech.training.metrics import (
    MetricTracker,
    compute_classification_metrics,
)


class TestComputeClassificationMetrics:
    """Tests for compute_classification_metrics function."""
    
    @pytest.mark.unit
    def test_perfect_predictions(self):
        predictions = [0, 1, 0, 1, 0, 1]
        labels = [0, 1, 0, 1, 0, 1]
        
        metrics = compute_classification_metrics(predictions, labels)
        
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
    
    @pytest.mark.unit
    def test_all_wrong_predictions(self):
        predictions = [1, 0, 1, 0]
        labels = [0, 1, 0, 1]
        
        metrics = compute_classification_metrics(predictions, labels)
        
        assert metrics["accuracy"] == 0.0
    
    @pytest.mark.unit
    def test_handles_numpy_arrays(self):
        predictions = np.array([0, 1, 1, 0])
        labels = np.array([0, 1, 0, 1])
        
        metrics = compute_classification_metrics(predictions, labels)
        
        assert "accuracy" in metrics
        assert "f1" in metrics


class TestMetricTracker:
    """Tests for MetricTracker class."""
    
    @pytest.mark.unit
    def test_update_adds_metrics(self):
        tracker = MetricTracker()
        tracker.update({"loss": 0.5, "accuracy": 0.8})
        tracker.update({"loss": 0.3, "accuracy": 0.9})
        
        assert len(tracker.history["loss"]) == 2
        assert len(tracker.history["accuracy"]) == 2
    
    @pytest.mark.unit
    def test_get_best_max(self):
        tracker = MetricTracker()
        tracker.update({"f1": 0.7})
        tracker.update({"f1": 0.9})
        tracker.update({"f1": 0.8})
        
        epoch, value = tracker.get_best("f1", mode="max")
        
        assert epoch == 1
        assert value == 0.9
    
    @pytest.mark.unit
    def test_get_best_min(self):
        tracker = MetricTracker()
        tracker.update({"loss": 0.7})
        tracker.update({"loss": 0.3})
        tracker.update({"loss": 0.5})
        
        epoch, value = tracker.get_best("loss", mode="min")
        
        assert epoch == 1
        assert value == 0.3
    
    @pytest.mark.unit
    def test_get_latest(self):
        tracker = MetricTracker()
        tracker.update({"acc": 0.7})
        tracker.update({"acc": 0.9})
        
        assert tracker.get_latest("acc") == 0.9
    
    @pytest.mark.unit
    def test_summary(self):
        tracker = MetricTracker()
        tracker.update({"loss": 0.5})
        tracker.update({"loss": 0.3})
        
        summary = tracker.summary()
        
        assert "loss" in summary
        assert summary["loss"]["min"] == 0.3
        assert summary["loss"]["max"] == 0.5
        assert summary["loss"]["last"] == 0.3
