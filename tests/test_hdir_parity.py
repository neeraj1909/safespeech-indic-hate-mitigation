"""Parity-oriented unit tests for zip-aligned behavior."""

import pytest

from safespeech.models.explainer import HateIntensityIdentifier


class TestLegacyHdirAggregation:
    """Tests for legacy_hdir token stitching and aggregation."""

    @pytest.mark.unit
    def test_legacy_word_stitching_merges_subwords(self):
        explainer = HateIntensityIdentifier.__new__(HateIntensityIdentifier)
        tokens = ["[CLS]", "hate", "##ful", "word", "[SEP]"]
        attrs = [0.0, 0.7, 0.3, 0.1, 0.0]

        words, scores = explainer._legacy_hdir_aggregate(tokens, attrs)

        assert words == ["hateful", "word"]
        assert scores[0] == pytest.approx(1.0)
        assert scores[1] == pytest.approx(0.1)

    @pytest.mark.unit
    def test_legacy_index_mapping_tracks_subwords(self):
        explainer = HateIntensityIdentifier.__new__(HateIntensityIdentifier)
        token_to_index = explainer._legacy_hdir_token_to_word_index(["a", "##b", "c"])
        assert token_to_index == [0, 0, 1]
