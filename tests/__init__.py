"""Test fixtures for SafeSpeech tests."""

import pytest


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return {
        "hate": "This is a hateful text with bad words",
        "non_hate": "This is a normal friendly message",
        "mixed": "Some text with @mention and http://url.com",
    }


@pytest.fixture
def sample_dataset_row():
    """Sample dataset row."""
    return {
        "text": "Sample text for testing",
        "label": 0,
    }
