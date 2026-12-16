"""Extractive summary: picks the most representative sentences."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer


def summarize(comments, max_sentences: int = 3) -> list:
    sentences = []
    for comment in comments:
        for s in re.split(r"(?<=[.!?])\s+", comment):
            if len(s.split()) >= 4 and s not in sentences:
                sentences.append(s)
    if len(sentences) <= max_sentences:
        return sentences
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    except ValueError:  # no usable words
        return sentences[:max_sentences]
    # Similarity of each sentence to all the others (centrality)
    centrality = (matrix @ matrix.T).sum(axis=1).A1
    chosen = []
    for i in centrality.argsort()[::-1]:
        # Skip near-duplicates of sentences already chosen
        if all((matrix[i] @ matrix[j].T).sum() < 0.6 for j in chosen):
            chosen.append(i)
        if len(chosen) == max_sentences:
            break
    return [sentences[i] for i in sorted(chosen)]
