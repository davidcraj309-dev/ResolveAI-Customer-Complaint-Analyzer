import streamlit as st

from nlp_utils import (
    analyze_sentiment,
    preprocess_text,
    predict_complaint,
    analyzer
)

st.set_page_config(
    page_title="ResolveAI",
    layout="wide"
)

st.title("ResolveAI")
st.subheader("Intelligent Customer Sentiment & Complaint Analysis")

st.divider()

text = st.text_area(
    "Enter Customer Review",
    height=150,
    placeholder="Enter your customer review here..."
)

if st.button("Analyze Review", type="primary"):

    if text.strip():

        # Analyze customer review
        sentiment = analyze_sentiment(text)

        category = predict_complaint(text)

        cleaned_text = preprocess_text(text)

        scores = analyzer.polarity_scores(text)

        # Display results
        st.subheader("Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Sentiment", sentiment)

        col2.metric("Complaint Category", category)

        col3.metric("Sentiment Score", scores["compound"])

        # Sentiment breakdown
        st.subheader("Sentiment Breakdown")

        st.write("Positive")
        st.progress(scores["pos"])

        st.write("Neutral")
        st.progress(scores["neu"])

        st.write("Negative")
        st.progress(scores["neg"])

        # NLP explanation
        st.subheader("How NLP Processes Your Review")

        with st.expander("View NLP Processing", expanded=True):

            st.write("Original Text:")
            st.info(text)

            st.write("Preprocessed Text:")
            st.code(cleaned_text)

            st.write("Feature Extraction: TF-IDF")

            st.write("ML Model: Logistic Regression")

            st.write("Sentiment Analysis: VADER")

    else:
        st.warning("Please enter a customer review.")

st.divider()

st.caption(
    "Built using Python, NLTK, TF-IDF, "
    "Logistic Regression, VADER and Streamlit"
)