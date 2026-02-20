"""Text preprocessing utilities for SafeSpeech."""

import re


def clean_text(
    text: str,
    remove_urls: bool = True,
    remove_mentions: bool = True,
    remove_newlines: bool = True,
    lowercase: bool = False,
    keep_punctuation: list[str] | None = None,
) -> str:
    """
    Clean text for model input.

    Args:
        text: Input text to clean
        remove_urls: Remove HTTP/HTTPS URLs and www links
        remove_mentions: Remove @mentions
        remove_newlines: Replace newlines with spaces
        lowercase: Convert to lowercase
        keep_punctuation: List of punctuation to keep (default: ['.', ',', '?'])

    Returns:
        Cleaned text string
    """
    if keep_punctuation is None:
        keep_punctuation = [".", ",", "?"]

    if not isinstance(text, str):
        return ""

    cleaned = text

    if remove_urls:
        cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)

    if remove_mentions:
        cleaned = re.sub(r"@\w+", "", cleaned)

    if remove_newlines:
        cleaned = re.sub(r"\n+", " ", cleaned)

    punctuation_pattern = r"[^\w\s" + "".join(re.escape(p) for p in keep_punctuation) + "]"
    cleaned = re.sub(punctuation_pattern, "", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip()

    if lowercase:
        cleaned = cleaned.lower()

    return cleaned


def clean_text_for_mlm(text: str) -> str:
    """
    Clean text specifically for MLM training.

    More aggressive cleaning:
    - Remove all punctuation
    - Remove URLs and usernames
    - Lowercase
    - Fill missing values

    Args:
        text: Input text to clean

    Returns:
        Cleaned text for MLM
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = text.lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)
    cleaned = re.sub(r"@\w*", "", cleaned)
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip()

    return cleaned


def preprocess_for_classification(text: str) -> str:
    """
    Preprocess text for hate speech classification.

    Following the paper's preprocessing:
    - Remove URLs (www, http, https)
    - Remove mentions (@)
    - Remove newlines
    - Remove most punctuation except (., ,, ?)

    Args:
        text: Raw input text

    Returns:
        Preprocessed text ready for tokenization
    """
    return clean_text(
        text,
        remove_urls=True,
        remove_mentions=True,
        remove_newlines=True,
        lowercase=False,
        keep_punctuation=[".", ",", "?"],
    )


def convert_label_to_int(label: str | int) -> int:
    """
    Convert label to integer.

    Handles various label formats:
    - "hate", "HOF", "1", 1 -> 1
    - "non-hate", "NOT", "0", 0 -> 0

    Args:
        label: Label in string or integer format

    Returns:
        Integer label (0 or 1)
    """
    if isinstance(label, int):
        return label

    label_str = str(label).lower().strip()

    if label_str in ("hate", "hof", "1", "abusive", "offensive"):
        return 1
    elif label_str in ("non-hate", "not", "0", "non-abusive", "clean"):
        return 0
    else:
        try:
            return int(float(label_str))
        except ValueError:
            raise ValueError(f"Unknown label format: {label}")


def convert_hasoc_task1_to_int(label: str | int) -> int:
    """
    Convert HASOC Task-1 label to binary target.

    Compatibility mode with the contributor zip behavior:
    - "HOF" -> 1
    - any other value -> 0
    """
    if isinstance(label, int):
        return 1 if label == 1 else 0
    return 1 if str(label).strip().upper() == "HOF" else 0
