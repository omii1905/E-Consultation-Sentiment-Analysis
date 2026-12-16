"""Loading and cleaning of consultation comments."""
import html
import re

import pandas as pd


def clean_text(text) -> str:
    """Remove HTML tags, URLs and extra spaces. Keeps punctuation for VADER."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return a copy with a cleaned 'comment' column and empty rows removed."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in the data.")
    out = df.copy()
    out["comment"] = out[column].apply(clean_text)
    return out[out["comment"] != ""].reset_index(drop=True)
