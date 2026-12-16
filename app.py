"""Streamlit dashboard for E-Consultation Sentiment Analysis."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.keywords import make_wordcloud, top_keywords
from src.preprocess import prepare
from src.sentiment import analyze
from src.summarizer import summarize

SAMPLE = Path(__file__).parent / "data" / "sample_comments.csv"

st.set_page_config(page_title="E-Consultation Sentiment Analysis", layout="wide")
st.title("E-Consultation Sentiment Analysis")
st.write("See what stakeholders think about a draft proposal.")

uploaded = st.sidebar.file_uploader("Upload comments (CSV)", type="csv")
try:
    raw = pd.read_csv(uploaded if uploaded is not None else SAMPLE)
except Exception as error:
    st.error(f"Could not read this file. Save it as a UTF-8 CSV. ({error})")
    st.stop()
if uploaded is None:
    st.sidebar.info("Showing sample data. Upload a CSV to analyse your own.")

columns = list(raw.columns)
default = columns.index("comment") if "comment" in columns else 0
column = st.sidebar.selectbox("Comment column", columns, index=default)

data = prepare(raw, column)
if data.empty:
    st.warning("No comments found. Choose a different column.")
    st.stop()
results = analyze(data)

counts = results["sentiment"].value_counts()
cols = st.columns(4)
cols[0].metric("Comments", len(results))
for col, name in zip(cols[1:], ["Positive", "Negative", "Neutral"]):
    n = int(counts.get(name, 0))
    col.metric(name, n, f"{n / len(results):.0%} of total", delta_color="off")

overview, words, table = st.tabs(["Overview", "Keywords", "All comments"])

with overview:
    st.subheader("Sentiment distribution")
    st.bar_chart(counts)
    st.subheader("Key points by sentiment")
    for name in ["Positive", "Negative", "Neutral"]:
        subset = results.loc[results["sentiment"] == name, "comment"]
        with st.expander(f"{name} ({len(subset)})", expanded=name != "Neutral"):
            for sentence in summarize(subset) or ["No comments in this group."]:
                st.write(f"- {sentence}")

with words:
    image = make_wordcloud(results["comment"])
    if image is None:
        st.info("Not enough words to build a word cloud.")
    else:
        st.image(image)
        st.dataframe(pd.DataFrame(top_keywords(results["comment"]),
                                  columns=["Keyword", "Count"]), hide_index=True)

with table:
    chosen = st.multiselect("Filter by sentiment", ["Positive", "Negative", "Neutral"],
                            default=["Positive", "Negative", "Neutral"])
    view = results[results["sentiment"].isin(chosen)]
    st.dataframe(view[["comment", "sentiment", "score"]], hide_index=True)
    st.download_button("Download results", view.to_csv(index=False),
                       "sentiment_results.csv", "text/csv")
