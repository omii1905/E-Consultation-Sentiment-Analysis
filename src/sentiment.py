"""Rule-based sentiment analysis using VADER (English)."""
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def label_for(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'score' (-1 to 1) and 'sentiment' columns."""
    out = df.copy()
    out["score"] = [_analyzer.polarity_scores(c)["compound"] for c in out["comment"]]
    out["sentiment"] = out["score"].apply(label_for)
    return out
