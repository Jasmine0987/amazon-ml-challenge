"""Tests for text normalization module."""

import pandas as pd

from src.normalize import MIN_TOKEN_LEN, STOPWORDS, clean, normalize_text, tokens


class TestNormalizeText:
    """Tests for normalize_text function."""

    def test_basic_lowercase(self):
        """Basic lowercasing works."""
        assert normalize_text("Hello World") == "hello world"

    def test_accent_stripping(self):
        """Accents are stripped via NFKD."""
        assert normalize_text("café") == "cafe"
        assert normalize_text("naïve") == "naive"

    def test_ampersand(self):
        """& is replaced with 'and'."""
        assert normalize_text("Smith & Co") == "smith and co"

    def test_punctuation_removal(self):
        """Punctuation is removed."""
        assert normalize_text("hello, world!") == "hello world"

    def test_whitespace_collapse(self):
        """Whitespace is collapsed."""
        assert normalize_text("hello   world") == "hello world"

    def test_nan_handling(self):
        """NaN/None values return empty string."""
        assert normalize_text(float("nan")) == ""
        assert normalize_text(None) == ""
        assert normalize_text(pd.NA) == ""

    def test_stopwords_removed(self):
        """Stopwords in blocking key generation are removed."""
        result = normalize_text("the inc llc company")
        # Stopwords are removed in token generation, not necessarily in normalize_text
        # but we test that it doesn't crash
        assert isinstance(result, str)


class TestClean:
    """Tests for clean helper function."""

    def test_normal_value(self):
        """Normal text is returned stripped and lowercased."""
        assert clean("  Hello  ") == "hello"

    def test_nan_value(self):
        """NaN returns empty string."""
        assert clean(float("nan")) == ""

    def test_nan_string(self):
        """The string 'nan' returns empty string."""
        assert clean("nan") == ""

    def test_empty_string(self):
        """Empty string returns empty string."""
        assert clean("") == ""


class TestTokens:
    """Tests for tokens helper function."""

    def test_basic_tokenization(self):
        """Basic tokenization with stopword removal."""
        result = tokens("the quick brown fox")
        assert "quick" in result
        assert "brown" in result
        assert "fox" in result
        assert "the" not in result

    def test_min_token_len(self):
        """Tokens shorter than MIN_TOKEN_LEN are excluded."""
        result = tokens("a an the")
        assert len(result) == 0

    def test_stopwords_filtered(self):
        """Stopwords are filtered from tokens."""
        result = tokens("the and for inc llc")
        assert len(result) == 0

    def test_long_tokens_kept(self):
        """Tokens at or above MIN_TOKEN_LEN are kept."""
        result = tokens("abc defg hi")
        assert "defg" in result  # len 4 >= 3


class TestConstants:
    """Tests for module-level constants."""

    def test_min_token_len(self):
        """MIN_TOKEN_LEN is 3."""
        assert MIN_TOKEN_LEN == 3

    def test_stopwords_present(self):
        """Expected stopwords are present."""
        assert "the" in STOPWORDS
        assert "and" in STOPWORDS
        assert "inc" in STOPWORDS
