import re
import nltk
import joblib

from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.sentiment import SentimentIntensityAnalyzer

# Download NLP resources
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("vader_lexicon", quiet=True)

# Initialize NLP tools
stop_words = set(stopwords.words("english")) - {
    "no", "not", "nor", "never"
}

stemmer = PorterStemmer()
analyzer = SentimentIntensityAnalyzer()

# Load trained model
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models/complaint_model.pkl"
)

vectorizer = joblib.load(
    BASE_DIR / "models/tfidf_vectorizer.pkl"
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


# 2. Complaint prediction
def predict_complaint(text):

    cleaned_text = preprocess_text(text)

    transformed_text = vectorizer.transform(
        [cleaned_text]
    )

    if transformed_text.nnz == 0:
        return "Unknown"

    return model.predict(transformed_text)[0]


# 3. Sentiment analysis
def analyze_sentiment(text):

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        return "Positive"

    elif compound <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# 4. Priority detection
def detect_priority(text):

    urgent_words = [
        "urgent",
        "fraud",
        "emergency",
        "charged twice"
    ]

    for word in urgent_words:

        if word in text.lower():
            return "High"

    if analyze_sentiment(text) == "Negative":
        return "Medium"

    return "Low"


# 5. Order ID extraction
def extract_order_id(text):

    match = re.search(
        r"\bORD\d+\b", text, re.IGNORECASE
    )

    if match:
        return match.group().upper()

    return "Not provided"


# 6. Department assignment
def assign_department(category):

    departments = {
        "Damage": "Returns",
        "Delay": "Logistics",
        "Refund": "Finance",
        "Wrong Item": "Warehouse",
        "Payment": "Payments",
        "Missing Item": "Fulfillment",
        "Cancellation": "Order Management",
        "Other": "Customer Support"
    }

    return departments.get(
        category, "Customer Support"
    )


# 7. Combined complaint analysis
def analyze_complaint(text):

    category = predict_complaint(text)

    return {
        "Complaint": text,
        "Category": category,
        "Sentiment": analyze_sentiment(text),
        "Priority": detect_priority(text),
        "Order ID": extract_order_id(text),
        "Department": assign_department(category)
    }