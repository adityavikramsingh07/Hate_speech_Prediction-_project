"""Text cleaning, model and evaluation for the hate speech classifier."""

import re
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union

DATA = Path(__file__).parent / "data" / "labeled_data.csv"
LABELS = {0: "hate speech", 1: "offensive, not hate", 2: "neither"}
SEED = 42


def clean(text: str) -> str:
    """Remove links, retweet marks and HTML codes. User names become one word, so the model cannot learn people."""
    text = re.sub(r"&\w+;|https?://\S+", " ", text)
    text = re.sub(r"@\w+", " someuser ", text)
    text = re.sub(r"\bRT\b", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_split():
    df = pd.read_csv(DATA)
    # stratify keeps the same share of each class in both parts (only 6% of tweets are hate speech)
    return train_test_split(df["tweet"], df["class"], test_size=0.2, random_state=SEED, stratify=df["class"])


def build():
    words = TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    # Pieces of words catch misspellings such as "h8" that whole words miss
    pieces = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True)
    # class_weight stops the model from ignoring the rare hate speech class
    return make_pipeline(
        make_union(words, pieces),
        LogisticRegression(alpha=1 / 3, class_weight="balanced", max_iter=2000),
    )


def always_most_common():
    """A model that learns nothing. Any real model must beat it."""
    return DummyClassifier(strategy="most_frequent")


def score(model, x, y) -> dict:
    predicted = model.predict(x)
    return {
        "accuracy": round(accuracy_score(y, predicted), 3),
        "macro_f1": round(f1_score(y, predicted, average="macro"), 3),
    }
