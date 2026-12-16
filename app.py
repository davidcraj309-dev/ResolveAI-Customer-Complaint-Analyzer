import streamlit as st
import pandas as pd
from nlp_utils import analyze_complaint

# Page Setup
st.set_page_config(layout="wide")
st.title("ResolveAI")
st.caption("AI-Powered Customer Complaint Analytics")
st.divider()

# Tabs
tab1, tab2 = st.tabs(["Single Analysis", "Bulk Analysis"])

# Single Analysis
with tab1:
    text = st.text_area("Enter Customer Complaint")

    if st.button("Analyze") and text.strip():
        result = analyze_complaint(text)
        st.write(result)

# Bulk Analysis
with tab2:
    file = st.file_uploader("Upload CSV", type="csv")

    if file:
        df = pd.read_csv(file)

        if "review" not in df.columns:
            st.error("Review column missing.")
            st.stop()

        results = []

        for text in df["review"].dropna():
            results.append(analyze_complaint(str(text)))

        data = pd.DataFrame(results)

        st.subheader("Dashboard")
        st.metric("Total Complaints", len(data))

        if not data.empty:
            st.bar_chart(data["Category"].value_counts())
            st.dataframe(data)
            st.download_button("Download Results", data.to_csv(index=False), "results.csv")