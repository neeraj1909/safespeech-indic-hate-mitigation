"""Tests for data preprocessing."""

import pytest

from safespeech.data.preprocessing import (
    clean_text,
    clean_text_for_mlm,
    convert_hasoc_task1_to_int,
    convert_label_to_int,
    preprocess_for_classification,
)


class TestCleanText:
    """Tests for clean_text function."""

    @pytest.mark.unit
    def test_removes_urls(self):
        text = "Check this http://example.com and www.test.com"
        result = clean_text(text, remove_urls=True)
        assert "http" not in result
        assert "www" not in result

    @pytest.mark.unit
    def test_removes_mentions(self):
        text = "Hello @user123 how are you"
        result = clean_text(text, remove_mentions=True)
        assert "@user123" not in result

    @pytest.mark.unit
    def test_removes_newlines(self):
        text = "Line one\nLine two\n\nLine three"
        result = clean_text(text, remove_newlines=True)
        assert "\n" not in result

    @pytest.mark.unit
    def test_keeps_specified_punctuation(self):
        text = "Hello, world! How are you?"
        result = clean_text(text, keep_punctuation=[".", ",", "?"])
        assert "," in result
        assert "?" in result
        assert "!" not in result

    @pytest.mark.unit
    def test_handles_empty_string(self):
        result = clean_text("")
        assert result == ""

    @pytest.mark.unit
    def test_handles_none(self):
        result = clean_text(None)
        assert result == ""


class TestCleanTextForMLM:
    """Tests for clean_text_for_mlm function."""

    @pytest.mark.unit
    def test_lowercases_text(self):
        text = "Hello WORLD"
        result = clean_text_for_mlm(text)
        assert result == "hello world"

    @pytest.mark.unit
    def test_removes_all_punctuation(self):
        text = "Hello, world! How are you?"
        result = clean_text_for_mlm(text)
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    @pytest.mark.unit
    def test_removes_urls_and_mentions(self):
        text = "@user check http://url.com"
        result = clean_text_for_mlm(text)
        assert "@" not in result
        assert "http" not in result


class TestConvertLabelToInt:
    """Tests for convert_label_to_int function."""

    @pytest.mark.unit
    def test_converts_hate_labels(self):
        assert convert_label_to_int("hate") == 1
        assert convert_label_to_int("HOF") == 1
        assert convert_label_to_int("1") == 1
        assert convert_label_to_int(1) == 1

    @pytest.mark.unit
    def test_converts_non_hate_labels(self):
        assert convert_label_to_int("non-hate") == 0
        assert convert_label_to_int("NOT") == 0
        assert convert_label_to_int("0") == 0
        assert convert_label_to_int(0) == 0

    @pytest.mark.unit
    def test_raises_on_unknown(self):
        with pytest.raises(ValueError):
            convert_label_to_int("unknown_label")


class TestConvertHasocTask1ToInt:
    """Tests for HASOC task-1 compatibility mapping."""

    @pytest.mark.unit
    def test_maps_hof_to_one(self):
        assert convert_hasoc_task1_to_int("HOF") == 1
        assert convert_hasoc_task1_to_int("hof") == 1

    @pytest.mark.unit
    def test_maps_other_values_to_zero(self):
        assert convert_hasoc_task1_to_int("NOT") == 0
        assert convert_hasoc_task1_to_int("OTHER") == 0
        assert convert_hasoc_task1_to_int(0) == 0


class TestPreprocessForClassification:
    """Tests for preprocess_for_classification function."""

    @pytest.mark.unit
    def test_cleans_text_properly(self):
        text = "@user Hello\nhttp://url.com world!"
        result = preprocess_for_classification(text)

        assert "@user" not in result
        assert "\n" not in result
        assert "http" not in result
        assert "!" not in result
        assert "Hello" in result
        assert "world" in result
