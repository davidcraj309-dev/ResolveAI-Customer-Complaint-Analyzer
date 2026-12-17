import re
import joblib
import pandas as pd
import streamlit as st
from simplemma import lemmatize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 1. Load Model
bundle = joblib.load("models/resolveai.joblib")

model = bundle["model"]
vectorizer = bundle["vectorizer"]
method = bundle["method"]

stop_words = ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "without"}
stemmer = PorterStemmer()


# 2. Text Preprocessing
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


# 3. Prediction
def predict_complaint(text):

    cleaned = preprocess_text(text)
    features = vectorizer.transform([cleaned])

    if features.nnz == 0:
        return "Unknown", None

    category = model.predict(features)[0]
    confidence = model.predict_proba(features).max()

    if confidence < 0.50:
        category = "Manual Review"

    return category, round(float(confidence) * 100, 2)


# 4. Streamlit UI
st.title("ResolveAI")
st.caption("Customer Complaint Analysis")

tab1, tab2, tab3 = st.tabs([
    "Single Analysis",
    "Bulk Analysis",
    "Dashboard"
])


# 5. Single Analysis
with tab1:

    text = st.text_area("Enter Complaint")

    if st.button("Analyze") and text.strip():

        category, confidence = predict_complaint(text)

        st.write("Category:", category)
        st.write("Confidence (%):", confidence)


# 6. Bulk Analysis
with tab2:

    file = st.file_uploader("Upload CSV", type="csv")

    if file is not None:

        df = pd.read_csv(file, keep_default_na=False)

        if "review" not in df.columns:
            st.warning("CSV must contain a review column")
            st.stop()

        rows = []

        for review in df["review"]:
            category, confidence = predict_complaint(str(review))
            rows.append([review, category, confidence])

        results = pd.DataFrame(
            rows,
            columns=["Review", "Category", "Confidence (%)"]
        )

        st.dataframe(results)

        st.download_button(
            "Download Results",
            results.to_csv(index=False),
            "predictions.csv"
        )


# 7. Dashboard
with tab3:

    if file is not None:

        st.metric("Total Complaints", len(results))

        st.subheader("Complaint Distribution")

        st.bar_chart(results["Category"].value_counts())

    else:
        st.info("Upload a CSV file first.")