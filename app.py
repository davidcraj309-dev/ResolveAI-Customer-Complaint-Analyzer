import streamlit as st
import matplotlib.pyplot as plt

from nlp_utils import (
    analyze_sentiment, predict_complaint,
    preprocess_text, analyzer, model, vectorizer
)

st.set_page_config(page_title="ResolveAI", layout="centered")

# UI Styling
st.markdown("""
<style>
h1 {font-size: 44px !important; color: #60a5fa;}
h2, h3 {font-size: 24px !important;}
p, label {font-size: 16px !important;}

.stTextArea textarea {
    font-size: 18px !important;
}

[data-testid="stMetric"] {
    background: #1e293b;
    padding: 18px;
    border: 1px solid #334155;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 30px !important;
}
</style>
""", unsafe_allow_html=True)

# Application Title
st.title("ResolveAI – AI-Powered Customer Complaint & Sentiment Analytics")
st.subheader("AI-Powered Customer Review Analytics")


# Customer Review Input
text = st.text_area("Enter Customer Review", height=120)

if st.button("Analyze Review", type="primary"):

    if text.strip():

        cleaned = preprocess_text(text)
        features = vectorizer.transform([cleaned])

        category = predict_complaint(text)
        sentiment = analyze_sentiment(text)
        scores = analyzer.polarity_scores(text)

        confidence = model.predict_proba(features).max() * 100

        # Prediction Results
        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        col1.metric("Sentiment", sentiment)
        col2.metric("Complaint Category", category)

        col3, col4 = st.columns(2)

        col3.metric(
            "Model Confidence",
            f"{confidence:.2f}%" if category != "Unknown" else "N/A"
        )

        col4.metric("Sentiment Score", scores["compound"])

        # Sentiment Graph
        st.subheader("Sentiment Breakdown")

        labels = ["Positive", "Neutral", "Negative"]

        values = [
            scores["pos"] * 100,
            scores["neu"] * 100,
            scores["neg"] * 100
        ]

        plt.style.use("dark_background")

        fig, ax = plt.subplots(figsize=(7, 3.5))

        bars = ax.bar(labels, values, color="#339af0", width=0.5)

        ax.bar_label(bars, fmt="%.0f%%", padding=5, fontsize=13)

        ax.set_yticks(range(0, 101, 20))
        ax.set_yticklabels([f"{i}%" for i in range(0, 101, 20)])
        ax.set_ylim(0, 115)

        ax.grid(axis="y", linestyle="--", alpha=0.2)
        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.tick_params(labelsize=12, length=0)

        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        st.pyplot(fig)
        plt.close(fig)

        # NLP Explanation
        with st.expander("How NLP Works"):

            st.write("**Preprocessed Text**")
            st.code(cleaned)

            st.write("**Feature Extraction:** TF-IDF")
            st.write("**ML Model:** Logistic Regression")
            st.write("**Model Test Accuracy:** 100% (Synthetic Dataset)")
            st.write("**Sentiment Engine:** VADER")

    else:
        st.warning("Please enter a review.")

st.divider()
st.caption("Python | NLTK | Scikit-learn | Streamlit")