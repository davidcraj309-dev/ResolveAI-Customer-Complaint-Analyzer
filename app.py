import csv
import io
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer
from simplemma import lemmatize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="ResolveAI", layout="wide")
st.title("ResolveAI")
st.caption("Customer complaints and review sentiment")

# 1. VADER reads the original review. Only categories need the saved model.
@st.cache_resource
def load_analyzer():
    return SentimentIntensityAnalyzer()


sia = load_analyzer()
stemmer = PorterStemmer()
stop_words = ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "without"}

path = Path(__file__).parent / "models" / "resolveai.joblib"
bundle = None
if path.exists():
    try:
        saved = joblib.load(path)
        if isinstance(saved, dict) and {"model", "vectorizer", "method"} <= saved.keys():
            bundle = saved
    except Exception as error:
        st.warning(f"Could not load the category model. {error}")

if bundle is None:
    st.info("Sentiment only. To enable categories, add your original models/resolveai.joblib.")


# 2. Predict the tone of the message.
def analyze_sentiment(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


# 3. Use the same cleaning steps as the category training notebook.
def preprocess_text(text):
    text = re.sub(r"n['’]t\b", " not", text.lower())
    words = re.findall("[a-z]+", text)
    words = [word for word in words if word not in stop_words]
    if bundle["method"] == "stemming":
        return " ".join(stemmer.stem(word) for word in words)
    return " ".join(lemmatize(word, lang="en") for word in words)


def analyze_review(text):
    result = {"Review": text, "Sentiment": analyze_sentiment(text)}
    if bundle is None:
        return result

    model = bundle["model"]
    features = bundle["vectorizer"].transform([preprocess_text(text)])
    if features.nnz == 0:
        result["Category"] = "Unknown"
        result["Category Confidence (%)"] = None
        return result

    scores = model.predict_proba(features)[0]
    label = model.classes_[scores.argmax()]
    result["Category"] = label if scores.max() >= 0.50 else "Manual Review"
    result["Category Confidence (%)"] = round(float(scores.max()) * 100, 2)
    return result


# 4. Read CSV files from Excel or a text editor.
def read_reviews(file):
    raw = file.getvalue()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")

    reader = csv.reader(io.StringIO(text), strict=True)
    header = next(reader, [])
    columns = [i for i, name in enumerate(header)
               if name.strip().lower() in ("review", "reviews")]
    if len(columns) != 1:
        raise ValueError("Use one column named review or Reviews.")

    reviews = []
    for row in reader:
        if not any(value.strip() for value in row):
            continue
        # Allow empty trailing commas. Never silently cut off review text.
        if len(row) < len(header) or any(row[len(header):]):
            raise ValueError(f'Check line {reader.line_num}. Put reviews containing commas in double quotes.')
        review = row[columns[0]].strip()
        if review:
            reviews.append(review)
    if not reviews:
        raise ValueError("The review column is empty.")
    return reviews


def clear_results():
    st.session_state.results = pd.DataFrame()


if "results" not in st.session_state:
    clear_results()

single, bulk, dashboard = st.tabs(["Single Analysis", "Bulk Analysis", "Dashboard"])

# 5. Analyze one message.
with single:
    text = st.text_area("Enter a customer review")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Enter a review first.")
        else:
            result = analyze_review(text.strip())
            st.subheader("Sentiment: " + result["Sentiment"])
            if "Category" in result:
                st.write("Category:", result["Category"])
                confidence = result["Category Confidence (%)"]
                st.write("Category confidence:", "N/A" if confidence is None else f"{confidence:.2f}%")


# 6. Analyze a CSV and filter the results.
with bulk:
    file = st.file_uploader("Upload a CSV with a review or Reviews column",
                            type="csv", on_change=clear_results)
    if file is not None:
        try:
            reviews = read_reviews(file)
        except UnicodeError:
            st.error("Cannot decode the file. Save it as CSV UTF-8 in Excel.")
        except csv.Error as error:
            st.error(f"Check your CSV quotes and commas. {error}")
        except ValueError as error:
            st.error(str(error))
        else:
            st.write("Non-empty reviews:", len(reviews))
            with st.expander("Preview first five reviews"):
                st.dataframe(pd.DataFrame({"Review": reviews[:5]}), hide_index=True)
            if st.button("Analyze All Reviews"):
                with st.spinner("Analyzing reviews..."):
                    rows = [analyze_review(review) for review in reviews]
                    st.session_state.results = pd.DataFrame(rows)

    results = st.session_state.results
    if not results.empty:
        filtered = results
        if "Category" in results:
            category = st.selectbox("Category", ["All"] + sorted(results["Category"].unique()))
            if category != "All":
                filtered = filtered[filtered["Category"] == category]
        tone = st.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])
        if tone != "All":
            filtered = filtered[filtered["Sentiment"] == tone]
        st.caption(f"Showing {len(filtered)} of {len(results)} reviews")
        st.dataframe(filtered, hide_index=True)
        st.download_button("Download filtered results", filtered.to_csv(index=False).encode("utf-8-sig"),
                           "predictions.csv", "text/csv")


# 7. The dashboard always uses the whole batch.
with dashboard:
    if results.empty:
        st.info("Upload a CSV in Bulk Analysis and click Analyze All Reviews.")
    else:
        st.caption("All analyzed reviews, before filters")
        counts = results["Sentiment"].value_counts()
        negative = results[results["Sentiment"] == "Negative"]
        a, b, c, d = st.columns(4)
        a.metric("Total reviews", len(results))
        b.metric("Positive", counts.get("Positive", 0))
        c.metric("Negative", len(negative))
        d.metric("Neutral", counts.get("Neutral", 0))
        st.metric("Negative review rate", f"{len(negative) / len(results):.1%}")
        st.subheader("Sentiment distribution")
        st.bar_chart(counts)
        if "Category" in results:
            categories = results["Category"]
            known = categories[~categories.isin(["Unknown", "Manual Review"])]
            st.write("Most frequent complaint:", ", ".join(known.mode()) or "Unclassified")
            st.bar_chart(categories.value_counts())
        st.subheader("Negative reviews")
        st.dataframe(negative, hide_index=True)
