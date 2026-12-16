# E-Consultation Sentiment Analysis

A dashboard that analyses stakeholder comments received on draft legislation
or policy through an e-consultation process.

## Features
- Classifies each comment as Positive, Negative or Neutral
- Summarises the key points in each sentiment group
- Shows a word cloud and top keywords
- Accepts CSV upload and exports the results

## Tech stack
Python, Streamlit, pandas, VADER, scikit-learn (TF-IDF), WordCloud

## Run locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Input format
A CSV file with one comment per row. A column named `comment` is picked
automatically; any other column can be selected in the sidebar.

## Tests
```bash
python -m pytest
```

## Project structure
```
app.py               Streamlit dashboard
src/preprocess.py    Text cleaning
src/sentiment.py     Sentiment scoring
src/summarizer.py    Extractive summary
src/keywords.py      Keywords and word cloud
data/                Sample comments (made up for demonstration)
tests/               Unit tests
```

## Limitations
- English only
- VADER is rule-based and can miss sarcasm, mixed opinions and legal wording
- Accuracy has not been measured on a labelled consultation dataset

## Future work
- Evaluate on labelled data and compare with a transformer model
- Add Hindi and Marathi support
- Clause-wise sentiment analysis
