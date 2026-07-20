import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pandas as pd
import streamlit as st
import plotly.express as px
from config import RESULTS_PATH

st.set_page_config(page_title="Adaptive RAG Eval Dashboard", layout="wide")

@st.cache_data
def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)

results = load_results()
df = pd.json_normalize(results, sep=".")
df = df[df["case_id"].notna()]

st.title("Adaptive RAG Agent — Evaluation Dashboard")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total cases", len(df))
col2.metric("Routing pass rate", f"{(df['judges.routing.score'].mean())*100:.1f}%")
col3.metric("Avg faithfulness", f"{df['judges.faithfulness.score'].mean():.2f}")
col4.metric("Avg completeness", f"{df['judges.completeness.score'].mean():.2f}")

st.divider()

st.subheader("Pass rate by category")
df["overall_pass"] = (
    (df["judges.routing.score"] >= 1) &
    (df["judges.faithfulness.score"] >= 0.7) &
    (df["judges.completeness.score"] >= 0.7)
)
cat_pass = df.groupby("category")["overall_pass"].mean().reset_index()
st.plotly_chart(px.bar(cat_pass, x="category", y="overall_pass"), use_container_width=True)

st.subheader("Pass rate by difficulty")
diff_pass = df.groupby("difficulty")["overall_pass"].mean().reset_index()
st.plotly_chart(px.bar(diff_pass, x="difficulty", y="overall_pass", color="difficulty",
              category_orders={"difficulty": ["easy", "medium", "hard"]}), use_container_width=True)

st.subheader("Latency distribution")
st.plotly_chart(px.histogram(df, x="latency_sec", nbins=20, color="category"), use_container_width=True)

c1, c2 = st.columns(2)
c1.metric("p50 latency (s)", f"{df['latency_sec'].median():.2f}")
c2.metric("p95 latency (s)", f"{df['latency_sec'].quantile(0.95):.2f}")

st.subheader("Self-correction activity")
c1, c2 = st.columns(2)
c1.metric("Cases needing ≥1 retry", int((df["retries"] > 0).sum()))
c2.metric("Cases using fallback route", int(df["used_fallback"].sum()))

st.subheader("Failures")
failures = df[~df["overall_pass"]]
st.dataframe(failures[[
    "case_id", "category", "difficulty", "gold_route", "actual_route",
    "judges.routing.score", "judges.faithfulness.score", "judges.completeness.score",
]])

st.subheader("Inspect a case")
case_id = st.selectbox("Case", df["case_id"].tolist())
row = df[df["case_id"] == case_id].iloc[0]
st.write("**Query:**", row["query"])
st.write("**Route (gold → actual):**", f"{row['gold_route']} → {row['actual_route']}")
st.write("**Answer:**", row["answer"])
st.write("**Judge scores:**", {
    "routing": row["judges.routing.score"],
    "faithfulness": row["judges.faithfulness.score"],
    "completeness": row["judges.completeness.score"],
})
st.write("**Trace:**")
for step in row["trace"]:
    st.text(step)