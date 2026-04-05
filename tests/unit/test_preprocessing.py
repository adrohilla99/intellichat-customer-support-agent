"""Tests for the NLP preprocessing pipeline."""

import pytest
from app.ml.preprocessing.text_cleaner import TextCleaner
from app.ml.preprocessing.normalizer import TextNormalizer


class TestTextCleaner:
    def setup_method(self) -> None:
        self.cleaner = TextCleaner()

    def test_lowercases_input(self) -> None:
        assert self.cleaner.clean("Hello World") == "hello world"

    def test_strips_punctuation(self) -> None:
        result = self.cleaner.clean("Where is my order?!")
        assert "?" not in result
        assert "!" not in result

    def test_collapses_extra_whitespace(self) -> None:
        result = self.cleaner.clean("  hello   world  ")
        assert result == "hello world"

    def test_handles_empty_string(self) -> None:
        result = self.cleaner.clean("")
        assert result == ""

    def test_handles_only_punctuation(self) -> None:
        result = self.cleaner.clean("!!! ???")
        assert result.strip() == ""

    def test_preserves_alphanumeric(self) -> None:
        result = self.cleaner.clean("Order123")
        assert "order" in result
        assert "123" in result


class TestTextNormalizer:
    def setup_method(self) -> None:
        self.normalizer = TextNormalizer()

    def test_tokenizes_sentence(self) -> None:
        tokens = self.normalizer.tokenize("hello world")
        assert isinstance(tokens, list)
        assert len(tokens) == 2

    def test_stems_word(self) -> None:
        tokens = self.normalizer.stem(["running", "runs", "runner"])
        # All should reduce to same stem
        assert len(set(tokens)) <= 2

    def test_lemmatizes_word(self) -> None:
        tokens = self.normalizer.lemmatize(["running"])
        assert isinstance(tokens, list)
        assert len(tokens) == 1

    def test_full_pipeline_returns_tokens(self) -> None:
        tokens = self.normalizer.process("Hello! Where is my order?")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # Should not contain punctuation
        for tok in tokens:
            assert tok.isalpha() or tok.isnumeric()

    def test_full_pipeline_handles_empty(self) -> None:
        tokens = self.normalizer.process("")
        assert tokens == []

    def test_pipeline_lowercases(self) -> None:
        tokens = self.normalizer.process("HELLO WORLD")
        for tok in tokens:
            assert tok == tok.lower()
