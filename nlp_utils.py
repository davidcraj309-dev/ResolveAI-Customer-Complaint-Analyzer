
import re
import nltk
import joblib

from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from transformers import pipeline


# Download NLP resources
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)


# Initialize NLP tools
stop_words = set(stopwords.words("english")) - {
    "no", "not", "nor", "never"
}

stemmer = PorterStemmer()


# Load trained Logistic Regression model
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models/complaint_model.pkl"
)

vectorizer = joblib.load(
    BASE_DIR / "models/tfidf_vectorizer.pkl"
)


# Load pretrained RoBERTa model
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=-1
)


# 1. Text preprocessing
def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


# 2. Complaint prediction - Logistic Regression
def predict_complaint(text):

    cleaned_text = preprocess_text(text)

    features = vectorizer.transform([cleaned_text])

    if features.nnz == 0:
        return "Unknown"

    probabilities = model.predict_proba(features)[0]

    confidence = probabilities.max()

    if confidence >= 0.5:

        return model.classes_[probabilities.argmax()]

    else:

        return "Manual Review"


# 3. Sentiment analysis - RoBERTa
def analyze_sentiment(text):

    result = sentiment_model(
        text,
        truncation=True
    )

    sentiment = result[0]["label"]

    return sentiment.capitalize()


# 4. Get sentiment scores
def get_sentiment_scores(text):

    results = sentiment_model(
        text,
        top_k=None,
        truncation=True
    )

    scores = {
        item["label"].lower(): item["score"]
        for item in results
    }

    return scores


# 5. Priority detection
def detect_priority(text, sentiment=None):

    urgent_words = [
        "urgent",
        "fraud",
        "emergency",
        "charged twice"
    ]

    for word in urgent_words:

        if word in text.lower():
            return "High"

    if sentiment is None:
        sentiment = analyze_sentiment(text)

    if sentiment == "Negative":
        return "Medium"

    return "Low"


# 6. Order ID extraction
def extract_order_id(text):

    match = re.search(
        r"\bORD\d+\b", text, re.IGNORECASE
    )

    if match:
        return match.group().upper()

    return "Not provided"


# 7. Department assignment
def assign_department(category):

    departments = {
        "Damage": "Returns",
        "Delay": "Logistics",
        "Refund": "Finance",
        "Wrong Item": "Warehouse",
        "Payment": "Payments",
        "Missing Item": "Fulfillment",
        "Cancellation": "Order Management",
        "Other": "Customer Support",
        "Unknown": "Customer Support",
        "Manual Review": "Customer Support"
    }

    return departments.get(
        category, "Customer Support"
    )


# 8. Combined complaint analysis
def analyze_complaint(text):

    category = predict_complaint(text)

    sentiment = analyze_sentiment(text)

    return {
        "Complaint": text,
        "Category": category,
        "Sentiment": sentiment,
        "Priority": detect_priority(text, sentiment),
        "Order ID": extract_order_id(text),
        "Department": assign_department(category)
    }
