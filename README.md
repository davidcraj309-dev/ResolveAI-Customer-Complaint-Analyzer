# ResolveAI – AI-Powered Customer Complaint Analyzer

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Launch%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://resolveai-customer-complaint-analyzer-u7wp9nqfzvafgdbfirymgt.streamlit.app/)

**🌐 Live Application:** [Launch ResolveAI](https://resolveai-customer-complaint-analyzer-u7wp9nqfzvafgdbfirymgt.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

An intelligent customer complaint analysis system built using **Natural Language Processing (NLP), Machine Learning, and Sentiment Analysis** to automate complaint classification, identify customer sentiment, and prioritize customer support requests.

---

## 📌 Project Overview

E-commerce businesses receive numerous customer complaints related to damaged products, delivery delays, and refund issues.

Manually reviewing and categorizing these complaints can be time-consuming.

ResolveAI demonstrates how NLP and Machine Learning can transform unstructured customer feedback into structured, actionable insights through an interactive web application.

## 🚀 Key Features

- **Automated Complaint Classification** – Classifies customer complaints into predefined categories.
- **Sentiment Analysis** – Identifies Positive, Negative, and Neutral customer sentiment.
- **Priority Classification** – Assigns complaint priority using rule-based logic.
- **Single Complaint Analysis** – Analyzes individual customer complaints.
- **Bulk Complaint Analysis** – Processes multiple complaints using CSV files.
- **Interactive Analytics Dashboard** – Visualizes complaint statistics and category distributions.
- **Unknown Complaint Handling** – Handles inputs without recognized vocabulary.
- **Model Serialization** – Reuses trained models without retraining for every prediction.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Natural Language Processing | Customer complaint processing |
| Pandas | Dataset handling and analysis |
| Scikit-learn | Machine learning and text vectorization |
| Logistic Regression | Complaint classification |
| TF-IDF | Numerical text representation |
| NLTK | Text stemming |
| Simplemma | Text lemmatization |
| Regular Expressions | Text cleaning |
| VADER | Sentiment analysis |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Streamlit Cloud | Application deployment |
| Git & GitHub | Version control |

## 📂 Complaint Categories

| Category | Example |
|---|---|
| Damage | The product arrived broken. |
| Delay | My order has not arrived yet. |
| Refund | I have not received my refund. |

## 🧠 NLP Preprocessing Pipeline

The application transforms raw customer complaints into machine-readable numerical features.

```mermaid
flowchart TD
    A[Raw Customer Complaint] --> B[Lowercase Conversion]
    B --> C[Text Cleaning]
    C --> D[Tokenization]
    D --> E[Stopword Removal]
    E --> F[Stemming or Lemmatization]
    F --> G[TF-IDF Vectorization]
    G --> H[Logistic Regression]
    H --> I[Complaint Classification]
```

### NLP Techniques Implemented

| Technique | Purpose |
|---|---|
| Lowercase Conversion | Standardizes text |
| Regular Expressions | Removes unwanted characters |
| Tokenization | Splits text into individual words |
| Stopword Removal | Removes less informative words |
| Stemming | Reduces words to their stems |
| Lemmatization | Converts words into their base forms |
| TF-IDF | Converts text into weighted numerical features |

Negation words such as "not", "no", and "never" are preserved to retain important complaint context.

## 🤖 Machine Learning Model

**Algorithm: Logistic Regression**

Logistic Regression is used for multiclass text classification.

It learns relationships between TF-IDF features and complaint categories to classify new customer complaints.

### Machine Learning Workflow

1. Prepare labeled customer complaint datasets.
2. Perform exploratory data analysis.
3. Clean and preprocess complaint text.
4. Split the dataset into training and testing sets.
5. Fit the TF-IDF vectorizer on training text.
6. Transform training and testing text into numerical features.
7. Train the Logistic Regression model.
8. Evaluate classification performance.
9. Test new customer complaints.
10. Save the trained model and vectorizer.
11. Integrate the model with Streamlit.
12. Deploy the application on Streamlit Cloud.

## 💬 Sentiment Analysis

ResolveAI uses VADER to analyze customer sentiment.

| Compound Score | Sentiment |
|---|---|
| Score ≥ 0.05 | Positive |
| -0.05 < Score < 0.05 | Neutral |
| Score ≤ -0.05 | Negative |

Sentiment analysis helps customer support teams understand customer satisfaction and dissatisfaction.

## ⚙️ System Architecture

```mermaid
flowchart TD
    A[Customer Complaints] --> B[Streamlit Application]
    B --> C[Single Complaint]
    B --> D[Bulk CSV Upload]
    C --> E[Complaint Analysis Engine]
    D --> E
    E --> F[NLP Preprocessing]
    F --> G[TF-IDF Vectorization]
    G --> H[Logistic Regression]
    E --> I[VADER Sentiment Analysis]
    H --> J[Complaint Category]
    I --> K[Customer Sentiment]
    J --> L[Rule-Based Priority Classification]
    K --> L
    L --> M[Structured Analysis Results]
    M --> N[Analytics Dashboard]
```

## 📊 Example Prediction

**Customer Complaint:**

> My product arrived damaged. I am very disappointed.

**Illustrative Analysis:**

| Output | Result |
|---|---|
| Category | Damage |
| Sentiment | Negative |
| Priority | High |

The application converts customer feedback into structured information that can support complaint management workflows.

## 💻 Application Modules

### 1. Single Complaint Analysis

Users can enter an individual customer complaint and receive its predicted category, sentiment, and priority.

### 2. Bulk Complaint Analysis

Users can upload a CSV file containing multiple customer complaints and analyze them together.

### 3. Analytics Dashboard

Provides insights into:

- Total customer complaints
- Complaint category distribution
- Negative customer feedback
- High-priority complaints

## 📈 Model Evaluation

Classification performance can be evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Correctness of predicted categories |
| Recall | Ability to identify relevant complaints |
| F1 Score | Balance between precision and recall |
| Confusion Matrix | Comparison of actual and predicted categories |

## 📁 Project Structure

```text
ResolveAI-Customer-Complaint-Analyzer/
│
├── data/
│   └── Customer complaint datasets
│
├── models/
│   └── resolveai.joblib
│
├── ResolveAI_Customer_Complaint_Analyzer.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/davidcraj309-dev/ResolveAI-Customer-Complaint-Analyzer.git
```

### 2. Navigate to the Project

```bash
cd ResolveAI-Customer-Complaint-Analyzer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Sample CSV Input

Create a CSV file with a column named `review`.

```csv
review
My product arrived damaged
My order is late
I have not received my refund
```

Upload the CSV file through the Bulk Analysis module.

## ☁️ Cloud Deployment

ResolveAI is hosted on Streamlit Cloud.

**Access the application:** [Launch ResolveAI Live Demo](https://resolveai-customer-complaint-analyzer-u7wp9nqfzvafgdbfirymgt.streamlit.app/)

## 🏢 Real-World Business Applications

- E-commerce complaint management
- Customer support automation
- Customer feedback analytics
- Complaint prioritization
- Customer satisfaction monitoring
- Helpdesk ticket classification
- Customer experience management

## 🎯 Technical Skills Demonstrated

- Python Programming
- Natural Language Processing
- Text Preprocessing
- Regular Expressions
- Tokenization
- Stemming and Lemmatization
- TF-IDF Vectorization
- Multiclass Classification
- Logistic Regression
- Sentiment Analysis
- Model Evaluation
- Model Serialization
- Streamlit Application Development
- Cloud Deployment
- Git and GitHub

## 🔮 Future Enhancements

- BERT-based complaint classification
- Transformer-based sentiment analysis
- LLM-powered automated customer responses
- WhatsApp Business API integration
- Automated complaint routing
- Multilingual complaint analysis
- FastAPI backend integration
- PostgreSQL database integration
- Agentic AI-powered customer support

## ⚠️ Project Limitations

ResolveAI is a portfolio prototype trained on a limited complaint dataset. Its predictions depend on training data quality and vocabulary coverage.

VADER sentiment analysis and rule-based priority classification may not accurately interpret sarcasm, complex language, or every customer complaint.

Human verification is recommended before taking important customer support actions.

## 👨‍💻 Developer

**David Chinnappa Raj**

Aspiring Generative AI Developer

Focused on building intelligent business applications using Python, Machine Learning, Deep Learning, Natural Language Processing, and Generative AI.

**GitHub:** [davidcraj309-dev](https://github.com/davidcraj309-dev)

---

*Transforming customer complaints into actionable business intelligence through AI.*
