from pathlib import Path
import re
import joblib
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer
from simplemma import lemmatize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Load the saved model
st.set_page_config(page_title="ResolveAI", layout="wide")
model_path = Path(__file__).parent / "models" / "resolveai.joblib"
if not model_path.exists():
    st.error("Place resolveai.joblib inside the models folder beside app.py.")
    st.stop()
bundle = joblib.load(model_path)
model = bundle["model"]
vectorizer = bundle["vectorizer"]
stop_words = ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "without"}
stemmer = PorterStemmer()
sia = SentimentIntensityAnalyzer()

def preprocess_text(text):
    text = re.sub(r"n['’]t\b", " not", text.lower())
    words = re.findall("[a-z]+", text)
    words = [w for w in words if w not in stop_words]
    if bundle["method"] == "stemming":
        return " ".join(stemmer.stem(w) for w in words)
    return " ".join(lemmatize(w, lang="en") for w in words)

def analyze_sentiment(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"

def predict_complaint(text):
    sentiment = analyze_sentiment(text)
    features = vectorizer.transform([preprocess_text(text)])
    if features.nnz == 0:
        return "Unknown", sentiment, None

    scores = model.predict_proba(features)[0]
    category = model.classes_[scores.argmax()]
    if scores.max() < 0.50:
        category = "Manual Review"
    return category, sentiment, round(float(scores.max()) * 100, 2)

st.title("ResolveAI")
st.caption("Customer complaints and review sentiment")
single, bulk, dashboard = st.tabs(["Single Analysis", "Bulk Analysis", "Dashboard"])

with single:
    text = st.text_area("Enter a customer review")
    if st.button("Analyze") and text.strip():
        category, sentiment, confidence = predict_complaint(text)
        st.write("Category:", category)
        if sentiment == "Positive":
            st.success("Review sentiment: Positive")
        elif sentiment == "Negative":
            st.error("Review sentiment: Negative")
        else:
            st.info("Review sentiment: Neutral")
        st.write("Category confidence (%):", confidence if confidence is not None else "N/A")

# Clear previous predictions when the upload changes.
def clear_results():
    st.session_state.results = pd.DataFrame()

if "results" not in st.session_state:
    clear_results()

with bulk:
    st.subheader("Bulk review analysis")
    file = st.file_uploader("Upload a CSV with a review column", type="csv",
                            on_change=clear_results)
    if file is not None:
        try:
            df = pd.read_csv(file, dtype=str, keep_default_na=False)
        except ValueError:
            st.error("Upload a valid UTF-8 CSV file.")
            st.stop()

        df.columns = df.columns.str.strip().str.lower()
        if list(df.columns).count("review") != 1:
            st.warning("Include one column named review.")
            st.stop()

        reviews = df["review"].str.strip()
        reviews = reviews[reviews != ""]
        st.write("Non-empty reviews:", len(reviews))
        with st.expander("Preview dataset"):
            st.dataframe(df.head())

        if st.button("Analyze All Reviews", disabled=reviews.empty):
            rows = []
            with st.spinner("Analyzing reviews..."):
                for review in reviews:
                    category, sentiment, confidence = predict_complaint(review)
                    rows.append([review, category, sentiment, confidence])
            st.session_state.results = pd.DataFrame(
                rows, columns=["Review", "Category", "Sentiment", "Category Confidence (%)"]
            )
            st.success("Analysis complete. Open Dashboard for the full batch.")

    results = st.session_state.results
    if not results.empty:
        left, right = st.columns(2)
        category = left.selectbox("Category", ["All"] + sorted(results["Category"].unique()))
        sentiment = right.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])
        filtered = results
        if category != "All":
            filtered = filtered[filtered["Category"] == category]
        if sentiment != "All":
            filtered = filtered[filtered["Sentiment"] == sentiment]
        st.caption(f"Showing {len(filtered)} of {len(results)} reviews")
        st.dataframe(filtered, hide_index=True)
        st.download_button("Download filtered results", filtered.to_csv(index=False),
                           "predictions.csv", "text/csv")

with dashboard:
    st.subheader("Customer review dashboard")
    if results.empty:
        st.info("In Bulk Analysis, upload a CSV and click Analyze All Reviews.")
    else:
        st.caption("All reviews in the analyzed CSV, regardless of table filters")
        counts = results["Sentiment"].value_counts()
        negative = results[results["Sentiment"] == "Negative"]
        a, b, c, d = st.columns(4)
        a.metric("Total reviews", len(results))
        b.metric("Positive", counts.get("Positive", 0))
        c.metric("Negative", len(negative))
        d.metric("Neutral", counts.get("Neutral", 0))

        categories = results["Category"]
        known = categories[~categories.isin(["Unknown", "Manual Review"])]
        left, right = st.columns(2)
        left.metric("Most frequent complaint", ", ".join(known.mode()) or "Unclassified")
        right.metric("Negative review rate", f"{len(negative) / len(results):.1%}")

        left.subheader("Complaint distribution")
        left.bar_chart(categories.value_counts(), color="#4F8BF9")
        right.subheader("Sentiment distribution")
        right.bar_chart(counts, color="#16A085")
        st.subheader("Negative customer reviews")
        st.dataframe(negative, hide_index=True)
