import streamlit as st
import pandas as pd

from nlp_utils import (
    analyze_sentiment, predict_complaint,
    preprocess_text, analyzer, model, vectorizer
)

st.set_page_config(page_title="ResolveAI", layout="centered")

st.title("ResolveAI")
st.subheader("AI-Powered Customer Review Analytics")

text = st.text_area("Enter Customer Review", height=120)

if st.button("Analyze Review", type="primary"):

    if text.strip():

        cleaned = preprocess_text(text)
        features = vectorizer.transform([cleaned])

        category = predict_complaint(text)
        sentiment = analyze_sentiment(text)
        scores = analyzer.polarity_scores(text)

        confidence = model.predict_proba(features).max() * 100

        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        col1.metric("Sentiment", sentiment)
        col2.metric("Complaint Category", category)

        col3, col4 = st.columns(2)

        col3.metric("Model Confidence",
                    f"{confidence:.2f}%" if category != "Unknown" else "N/A")

        col4.metric("Sentiment Score", scores["compound"])

        st.subheader("Sentiment Breakdown")

        st.bar_chart(pd.Series({
            "Positive": scores["pos"],
            "Neutral": scores["neu"],
            "Negative": scores["neg"]
        }))

        with st.expander("How NLP Works"):

            st.write("**Preprocessed Text**")
            st.code(cleaned)

            st.write("**Feature Extraction:** TF-IDF")
            st.write("**ML Model:** Logistic Regression")
            st.write("**Sentiment Engine:** VADER")

    else:
        st.warning("Please enter a review.")

st.caption("Python | NLTK | Scikit-learn | Streamlit")