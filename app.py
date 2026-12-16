import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="ResolveAI 1.0", page_icon="💬")
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_resources():
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("vader_lexicon", quiet=True)
    model = joblib.load(BASE_DIR / "complaint_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    return model, vectorizer, SentimentIntensityAnalyzer()

model, vectorizer, analyzer = load_resources()
stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"no", "not", "nor", "never"}
stemmer = PorterStemmer()

def preprocess_text(text):

    # 1. Lowercase conversion
    text = text.lower()

    # 2. Regex cleaning
    text = re.sub(r"[^a-z\s]", " ", text)

    # 3. Tokenization
    tokens = word_tokenize(text)

    # 4. Stopword removal
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # 5. Stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    # 6. Join tokens
    return " ".join(tokens)

def analyze_sentiment(text):

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        return "Positive"

    elif compound <= -0.05:
        return "Negative"

    else:
        return "Neutral"

# Streamlit UI
st.title("💬 ResolveAI 1.0")
st.subheader("E-Commerce Customer Complaint Analyzer")
st.caption("Powered by NLP and Machine Learning")
message = st.text_area("Enter customer complaint")

if st.button("Analyze Complaint", type="primary"):
    if message.strip():
        cleaned = preprocess_text(message)
        transformed = vectorizer.transform([cleaned])
        category = model.predict(transformed)[0]
        sentiment = analyze_sentiment(message)
        scores = analyzer.polarity_scores(message)
        col1, col2 = st.columns(2)
        col1.metric("Complaint Category", category)
        col2.metric("Customer Sentiment", sentiment)
        st.write("Sentiment Score:", scores["compound"])
        st.bar_chart(pd.Series({"Positive": scores["pos"], "Neutral": scores["neu"], "Negative": scores["neg"]}))
        with st.expander("View NLP Processed Text"):
            st.write(cleaned)
        st.success("Analysis completed")
    else:
        st.warning("Please enter a complaint")
