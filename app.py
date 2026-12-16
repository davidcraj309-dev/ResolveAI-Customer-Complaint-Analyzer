import streamlit as st

from nlp_utils import analyze_sentiment

st.set_page_config(page_title="ResolveAI", layout="wide")

st.title("ResolveAI")
st.subheader("Customer Sentiment Analysis")

text = st.text_area("Enter Customer Review", height=150)

if st.button("Analyze Sentiment", type="primary"):

    if text.strip():

        sentiment = analyze_sentiment(text)

        if sentiment == "Positive":
            st.success(sentiment)

        elif sentiment == "Negative":
            st.error(sentiment)

        else:
            st.info(sentiment)

    else:
        st.warning("Please enter a review")