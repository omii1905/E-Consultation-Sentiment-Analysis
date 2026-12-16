"""Keyword counting and word cloud generation."""
from collections import Counter
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

# Keep negations out of the stop list so they stay visible
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "never"}


def top_keywords(comments, n: int = 15) -> list:
    words = []
    for comment in comments:
        words += [w for w in re.findall(r"[a-z]{3,}", comment.lower())
                  if w not in STOP_WORDS]
    return Counter(words).most_common(n)


def make_wordcloud(comments):
    frequencies = dict(top_keywords(comments, n=100))
    if not frequencies:
        return None
    cloud = WordCloud(width=1000, height=450, background_color="white",
                      colormap="viridis", random_state=42)
    return cloud.generate_from_frequencies(frequencies).to_image()
