
import streamlit as st
import matplotlib.pyplot as plt
import nltk
import re
import joblib

from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from transformers import pipeline

st.set_page_config(page_title="ResolveAI", layout="centered")

# 1. Download NLP resources
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english")) - {
    "no", "not", "nor", "never"
}

stemmer = PorterStemmer()

# 2. Load models
@st.cache_resource
def load_models():

    base = Path(__file__).resolve().parent

    model = joblib.load(base / "models/complaint_model.pkl")
    vectorizer = joblib.load(base / "models/tfidf_vectorizer.pkl")

    sentiment_model = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=-1
    )

    return model, vectorizer, sentiment_model


model, vectorizer, sentiment_model = load_models()

# 3. Text preprocessing
def preprocess_text(text):

    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)


# 4. Streamlit UI
st.title("ResolveAI")
st.subheader("AI-Powered Customer Complaint & Sentiment Analytics")

text = st.text_area("Enter Customer Review", height=120)

if st.button("Analyze Review", type="primary"):

    if text.strip():

        # Complaint Classification
        cleaned = preprocess_text(text)
        features = vectorizer.transform([cleaned])

        category = model.predict(features)[0]
        confidence = model.predict_proba(features).max()

        if features.nnz == 0:
            category = "Unknown"
        elif confidence < 0.5:
            category = "Manual Review"

        # Sentiment Analysis
        results = sentiment_model(
            text, top_k=None, truncation=True
        )

        scores = {
            item["label"].lower(): item["score"]
            for item in results
        }

        sentiment = max(scores, key=scores.get).capitalize()

        # Display Results
        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)
        col1.metric("Sentiment", sentiment)
        col2.metric("Complaint Category", category)

        col3, col4 = st.columns(2)
        col3.metric(
            "Classification Confidence",
            f"{confidence:.2%}" if category != "Unknown" else "N/A"
        )
        col4.metric("Sentiment Confidence", f"{max(scores.values()):.2%}")

        # Sentiment Graph
        st.subheader("Sentiment Breakdown")

        labels = ["Positive", "Neutral", "Negative"]
        values = [scores[label.lower()] * 100 for label in labels]

        plt.style.use("dark_background")

        fig, ax = plt.subplots(figsize=(7, 3.5))

        bars = ax.bar(labels, values, color="#339af0", width=0.5)

        ax.bar_label(bars, fmt="%.1f%%", padding=5)
        ax.set_ylim(0, 115)

        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        st.pyplot(fig)
        plt.close(fig)

        # NLP Explanation
        with st.expander("How NLP Works"):
            st.code(cleaned)
            st.write("Feature Extraction: TF-IDF")
            st.write("ML Model: Logistic Regression")
            st.write("Sentiment Model: RoBERTa")
            st.write("Classification Threshold: 0.5")

    else:
        st.warning("Please enter a review.")

st.divider()
st.caption("Python | NLTK | Scikit-learn | RoBERTa | Streamlit")
