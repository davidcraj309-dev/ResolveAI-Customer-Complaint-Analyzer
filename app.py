# 1. Import libraries

import streamlit as st
import pandas as pd
import joblib

from nlp_utils import preprocess_text, analyze_sentiment


# 2. Load saved models

model = joblib.load("models/complaint_model.pkl")

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# 3. Streamlit UI

st.title("💬 ResolveAI 1.0")

st.subheader("E-Commerce Customer Complaint Analyzer")

st.caption("Powered by NLP and Machine Learning")

message = st.text_area("Enter customer complaint")


# 4. Analyze complaint

if st.button("Analyze Complaint"):

    if message.strip():

        # NLP preprocessing
        cleaned = preprocess_text(message)

        # TF-IDF transformation
        transformed = vectorizer.transform([cleaned])

        # Complaint classification
        category = model.predict(transformed)[0]

        # Sentiment analysis
        sentiment = analyze_sentiment(message)

        # Display results
        st.subheader("Analysis Results")

        st.write("Complaint Category:", category)

        st.write("Customer Sentiment:", sentiment)

        st.write("Processed Text:", cleaned)

        st.success("Analysis completed")

    else:
        st.warning("Please enter a complaint")