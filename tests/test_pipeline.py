import pandas as pd
import pytest

from src.keywords import top_keywords
from src.preprocess import clean_text, prepare
from src.sentiment import analyze
from src.summarizer import summarize


def test_clean_text():
    assert clean_text("<p>Hello   world</p> https://x.com") == "Hello world"
    assert clean_text(None) == ""


def test_prepare_drops_empty_and_checks_column():
    df = pd.DataFrame({"comment": ["ok", "", None]})
    assert len(prepare(df, "comment")) == 1
    with pytest.raises(ValueError):
        prepare(df, "missing")


def test_sentiment_labels():
    df = pd.DataFrame({"comment": ["This is excellent.", "This is terrible.",
                                   "Section 2."]})
    assert list(analyze(df)["sentiment"]) == ["Positive", "Negative", "Neutral"]


def test_summary_and_keywords():
    text = ["The filing deadline is too short for firms."] * 3
    assert len(summarize(text)) == 1
    assert ("deadline", 3) in top_keywords(text)
