"""Cleans raw text before tokenization: lowercasing, punctuation removal, whitespace normalization."""

import re
import string


class TextCleaner:
    """Applies character-level cleaning before tokenization.

    Operations (in order):
    1. Lowercase
    2. Strip punctuation (non-alphanumeric, non-space)
    3. Collapse multiple whitespace to single space
    4. Strip leading/trailing whitespace
    """

    _punct_table = str.maketrans("", "", string.punctuation)

    def clean(self, text: str) -> str:
        """Return cleaned version of text.

        Args:
            text: Raw user input string.

        Returns:
            Cleaned string ready for tokenization.
        """
        text = text.lower()
        text = text.translate(self._punct_table)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
