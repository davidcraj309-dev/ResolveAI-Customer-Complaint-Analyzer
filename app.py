import streamlit as st
import pandas as pd
from nlp_utils import analyze_complaint

# 1. Page Setup
st.set_page_config(page_title="ResolveAI", layout="wide")

st.title("ResolveAI")
st.caption("AI-Powered Customer Complaint Analytics")
st.divider()

# 2. Store Results
if "data" not in st.session_state:
    st.session_state.data = pd.DataFrame()

# 3. Create Tabs
tab1, tab2, tab3 = st.tabs([
    "Single Analysis",
    "Bulk Analysis",
    "Dashboard"
])

# 4. Single Analysis
with tab1:

    text = st.text_area("Enter Customer Complaint")

    if st.button("Analyze"):

        if text.strip():
            result = analyze_complaint(text)
            st.dataframe([result])

        else:
            st.warning("Enter a complaint")


# 5. Bulk Analysis
with tab2:

    file = st.file_uploader("Upload CSV", type="csv")

    if file:
        df = pd.read_csv(file)
        st.dataframe(df.head())

        if "review" not in df.columns:
            st.error("Review column missing")

        elif st.button("Analyze All"):
            results = df["review"].dropna().astype(str).apply(analyze_complaint)
            st.session_state.data = pd.DataFrame(results.tolist())

    data = st.session_state.data

    if not data.empty:
        st.dataframe(data)

        st.download_button(
            "Download CSV",
            data.to_csv(index=False),
            "results.csv"
        )


# 6. Dashboard
with tab3:

    df = st.session_state.data

    if df.empty:
        st.info("Upload and analyze a CSV first")

    else:

        # KPI Cards
        a, b, c, d = st.columns(4)

        a.metric("Total Complaints", len(df))
        b.metric("Negative Sentiment", (df["Sentiment"] == "Negative").sum())
        c.metric("High Priority", (df["Priority"] == "High").sum())
        d.metric("Categories", df["Category"].nunique())

        # Category Chart
        st.subheader("Complaint Categories")
        st.bar_chart(df["Category"].value_counts())

        # Sentiment and Priority Charts
        left, right = st.columns(2)

        left.subheader("Sentiment Distribution")
        left.bar_chart(df["Sentiment"].value_counts())

        right.subheader("Priority Distribution")
        right.bar_chart(df["Priority"].value_counts())

        # Business Insights
        st.subheader("Business Insights")

        most = df["Category"].value_counts().idxmax()

        st.write("Most Reported Complaint:", most)