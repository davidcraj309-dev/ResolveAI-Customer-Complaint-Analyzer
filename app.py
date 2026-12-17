# 1. Import Libraries

import re
import joblib
import pandas as pd
import streamlit as st

from nltk.stem import PorterStemmer
from simplemma import lemmatize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# 2. Load Model

bundle = joblib.load("models/resolveai.joblib")

model = bundle["model"]
vectorizer = bundle["vectorizer"]
method = bundle["method"]


# 3. Initialize NLP Tools

stop_words = ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "without"}

stemmer = PorterStemmer()
sia = SentimentIntensityAnalyzer()


# 4. Text Preprocessing

def preprocess_text(text):

    text = text.lower()
    text = re.sub(r"n['’]t\b", " not", text)
    text = re.sub(r"[^a-z ]", " ", text)

    words = []

    for word in text.split():

        if word not in stop_words:

            if method == "stemming":
                word = stemmer.stem(word)
            else:
                word = lemmatize(word, lang="en")

            words.append(word)

    return " ".join(words)


# 5. Sentiment Analysis

def analyze_sentiment(text):

    score = sia.polarity_scores(text)["compound"]

    if score >= 0.05:
        return "Positive"

    elif score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# 6. Complaint Prediction

def predict_complaint(text):

    sentiment = analyze_sentiment(text)

    cleaned_text = preprocess_text(text)

    features = vectorizer.transform([cleaned_text])

    if features.nnz == 0:
        return "Unknown", sentiment, None

    category = model.predict(features)[0]

    confidence = model.predict_proba(features).max()

    if confidence < 0.50:
        category = "Manual Review"

    confidence = round(float(confidence) * 100, 2)

    return category, sentiment, confidence


# 7. Streamlit User Interface

st.set_page_config(page_title="ResolveAI", layout="wide")

st.title("ResolveAI")
st.caption("AI-Powered Customer Complaint and Sentiment Analysis")
st.divider()

tab1, tab2, tab3 = st.tabs([
    "Single Analysis",
    "Bulk Analysis",
    "Dashboard"
])


# 8. Single Analysis

with tab1:

    text = st.text_area("Enter Customer Review")

    if st.button("Analyze"):

        if text.strip():

            category, sentiment, confidence = predict_complaint(text)

            st.subheader("Analysis Results")

            st.write("Category:", category)

            if sentiment == "Positive":
                st.success("😊 Sentiment: Positive")

            elif sentiment == "Negative":
                st.error("😞 Sentiment: Negative")

            else:
                st.info("😐 Sentiment: Neutral")

            if confidence is not None:
                st.write("Category Confidence:", f"{confidence}%")
            else:
                st.write("Category Confidence: N/A")

        else:
            st.warning("Please enter a customer review")


# 9. Bulk Analysis

results = pd.DataFrame()

with tab2:

    file = st.file_uploader("Upload CSV File", type="csv")

    if file is not None:

        df = pd.read_csv(file, keep_default_na=False)

        if "review" not in df.columns:
            st.warning("CSV must contain a review column")
            st.stop()

        rows = []

        for review in df["review"]:

            review = str(review).strip()

            if review:

                category, sentiment, confidence = predict_complaint(review)

                rows.append([review, category, sentiment, confidence])

        results = pd.DataFrame(
            rows,
            columns=["Review", "Category", "Sentiment", "Confidence (%)"]
        )

        st.metric("Total Reviews", len(results))

        st.dataframe(results)

        st.download_button(
            "Download Results",
            results.to_csv(index=False),
            "predictions.csv",
            "text/csv"
        )


# 10. Dashboard

with tab3:

    if not results.empty:

        positive = (results["Sentiment"] == "Positive").sum()
        negative = (results["Sentiment"] == "Negative").sum()
        neutral = (results["Sentiment"] == "Neutral").sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", len(results))
        col2.metric("😊 Positive", positive)
        col3.metric("😞 Negative", negative)
        col4.metric("😐 Neutral", neutral)

        st.divider()

        st.subheader("Complaint Distribution")
        st.bar_chart(results["Category"].value_counts())

        st.subheader("Sentiment Distribution")
        st.bar_chart(results["Sentiment"].value_counts())

    else:
        st.info("Upload a CSV file to view the dashboard.")