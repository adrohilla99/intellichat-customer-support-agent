"""Download required NLTK corpora for IntelliChat preprocessing."""

import nltk


def download_nltk_resources() -> None:
    """Download tokenizers, lemmatizers, and stopwords used in preprocessing."""
    resources = [
        "punkt",
        "punkt_tab",
        "wordnet",
        "stopwords",
        "averaged_perceptron_tagger",
        "omw-1.4",
    ]
    for resource in resources:
        nltk.download(resource, quiet=True)
    print("NLTK resources downloaded.")


if __name__ == "__main__":
    download_nltk_resources()
