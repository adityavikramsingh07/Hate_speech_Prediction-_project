import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import always_most_common, build, clean, load_split, score  # noqa: E402


@pytest.fixture(scope="module")
def split():
    return load_split()


@pytest.fixture(scope="module")
def model(split):
    x_train, _, y_train, _ = split
    return build().fit(x_train, y_train)


def test_clean_removes_links_names_and_codes():
    assert clean("RT @someone: Hello &amp; welcome https://t.co/x") == "someuser : hello welcome"


def test_no_tweet_is_in_both_parts(split):
    x_train, x_test, _, _ = split
    assert not set(x_train) & set(x_test)


def test_beats_guessing_and_keeps_its_quality(split, model):
    x_train, x_test, y_train, y_test = split
    baseline = score(always_most_common().fit(x_train, y_train), x_test, y_test)
    result = score(model, x_test, y_test)
    assert result["accuracy"] > baseline["accuracy"] + 0.08
    assert result["macro_f1"] > 0.70


def test_friendly_text_is_not_flagged(model):
    assert list(model.predict(["I love this song, have a great day", "The train leaves at nine"])) == [2, 2]
