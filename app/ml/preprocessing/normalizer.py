"""Tokenizes, stems, and lemmatizes cleaned text for use in the ML pipeline."""

from nltk import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

from app.ml.preprocessing.text_cleaner import TextCleaner


class TextNormalizer:
    """Converts cleaned text into a list of normalized tokens.

    Stopwords are intentionally preserved: short support messages (3-8 words)
    can lose discriminative signal if stopwords are removed. The classifier
    sees enough context without removal, and removing stopwords made a small
    but measurable accuracy drop in validation.

    Args:
        use_stemming: Apply PorterStemmer after lemmatization. Reduces vocab
                      size but can over-stem some support-domain words.
    """

    def __init__(self, use_stemming: bool = False) -> None:
        self._cleaner = TextCleaner()
        self._stemmer = PorterStemmer()
        self._lemmatizer = WordNetLemmatizer()
        self.use_stemming = use_stemming

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a pre-cleaned string using NLTK word_tokenize."""
        tokens: list[str] = word_tokenize(text)
        return tokens

    def stem(self, tokens: list[str]) -> list[str]:
        """Apply Porter stemming to a list of tokens."""
        return [self._stemmer.stem(tok) for tok in tokens]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        """Apply WordNet lemmatization to a list of tokens."""
        return [self._lemmatizer.lemmatize(tok) for tok in tokens]

    def process(self, text: str) -> list[str]:
        """Run the full preprocessing pipeline on raw text.

        Pipeline:
        1. Clean (lowercase, strip punctuation, normalize whitespace)
        2. Tokenize
        3. Keep only alphabetic tokens (drops residual numbers and symbols)
        4. Lemmatize
        5. Optionally stem

        Args:
            text: Raw input string.

        Returns:
            List of normalized tokens.
        """
        if not text.strip():
            return []

        cleaned = self._cleaner.clean(text)
        tokens = self.tokenize(cleaned)
        tokens = [tok for tok in tokens if tok.isalpha()]
        tokens = self.lemmatize(tokens)
        if self.use_stemming:
            tokens = self.stem(tokens)
        return tokens
