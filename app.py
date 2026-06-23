import streamlit as st
import pandas as pd
from groq import Groq
import plotly.express as px
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Data Analyst Suite", layout="wide")

# ── API Key input ──────────────────────────────────────────────
with st.sidebar:
    st.title("Settings")
    api_key = st.text_input("Groq API Key", type="password",
                             value=os.getenv("GROQ_API_KEY", ""))
    st.caption("Get a free key at console.groq.com")
    st.markdown("---")
    st.markdown("**How to use:**\n1. Enter your Groq API key\n2. Upload the [Superstore CSV](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)\n3. Click the button in each tab")

if not api_key:
    st.warning("Add your Groq API key in the sidebar to get started.")
    st.stop()

client = Groq(api_key=api_key)

def ask_groq(prompt):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content

st.title("AI Data Analyst Suite")
st.caption("Decision Brief Generator + Auto-Analyst")

tab1, tab2 = st.tabs(["Decision Brief Generator", "Auto-Analyst"])


# ── Shared upload helper ───────────────────────────────────────
def load_csv(key):
    f = st.file_uploader("Upload CSV (e.g. Superstore dataset from Kaggle)", type="csv", key=key)
    if f:
        try:
            return pd.read_csv(f, encoding="latin1")
        except Exception as e:
            st.error(f"Could not read file: {e}")
    return None


def df_context(df, n_rows=40):
    """Build a compact text snapshot of the dataframe for the prompt."""
    stats = df.describe(include="all").round(2).to_string()
    sample = df.head(n_rows).to_string(index=False)
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0].to_string() if nulls.any() else "None"
    return (
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n"
        f"Columns: {df.columns.tolist()}\n"
        f"Missing values: {nulls}\n\n"
        f"Sample ({n_rows} rows):\n{sample}\n\n"
        f"Statistical summary:\n{stats}"
    )


# ══════════════════════════════════════════════════════════════
# TAB 1 — Decision Brief Generator
# ══════════════════════════════════════════════════════════════
with tab1:
    st.header("Decision Brief Generator")
    st.write("Upload business data → get an executive summary + recommended actions.")

    df1 = load_csv("tab1")

    if df1 is not None:
        st.subheader("Data Preview")
        st.dataframe(df1.head(10), use_container_width=True)
        st.caption(f"{df1.shape[0]:,} rows · {df1.shape[1]} columns")

        # Quick charts
        num_cols = df1.select_dtypes("number").columns.tolist()
        cat_cols = df1.select_dtypes("object").columns.tolist()

        if num_cols and cat_cols:
            col_a, col_b = st.columns(2)
            with col_a:
                x = st.selectbox("Group by (X axis)", cat_cols, key="d_cat")
            with col_b:
                y = st.selectbox("Metric (Y axis)", num_cols, key="d_num")

            agg = df1.groupby(x)[y].sum().reset_index().sort_values(y, ascending=False).head(10)
            fig = px.bar(agg, x=x, y=y, title=f"Top 10 {x} by {y}", color=y,
                         color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)

        if st.button("Generate Decision Brief", type="primary", key="btn1"):
            with st.spinner("Generating your decision brief..."):
                prompt = f"""You are a senior business analyst writing a Decision Brief for a C-suite executive.

Dataset:
{df_context(df1)}

Write the Decision Brief in this exact structure:

## Executive Summary
3–4 sentences explaining what this data represents and the single most important takeaway.

## Key Metrics
List 5 critical numbers with context (e.g. "Total revenue: $X — up/down from average").

## Patterns & Trends
3–5 bullet points on meaningful patterns. Cite specific numbers and comparisons.

## Recommended Business Actions
5 concrete, prioritized recommendations. Each must start with an action verb and reference data.

## Risk Flags
2–3 concerns or anomalies the business should watch.

Be specific. Reference actual values from the data. Avoid generic advice."""

                try:
                    result = ask_groq(prompt)
                    st.markdown("---")
                    st.markdown(result)

                    st.download_button(
                        "Download Brief as .txt",
                        data=result,
                        file_name="decision_brief.txt",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.error(f"Groq error: {e}")


# ══════════════════════════════════════════════════════════════
# TAB 2 — Auto-Analyst
# ══════════════════════════════════════════════════════════════
with tab2:
    st.header("Auto-Analyst")
    st.write("AI autonomously interprets data, surfaces hidden patterns, and writes analyst-grade insights.")

    df2 = load_csv("tab2")

    if df2 is not None:
        st.subheader("Data Preview")
        st.dataframe(df2.head(10), use_container_width=True)
        st.caption(f"{df2.shape[0]:,} rows · {df2.shape[1]} columns")

        # Auto-generated charts
        num_cols2 = df2.select_dtypes("number").columns.tolist()
        cat_cols2 = df2.select_dtypes("object").columns.tolist()

        if num_cols2 and cat_cols2:
            st.subheader("Auto-Charts")
            c1, c2 = st.columns(2)

            with c1:
                top_cat = cat_cols2[0]
                top_num = num_cols2[0]
                agg2 = df2.groupby(top_cat)[top_num].sum().reset_index().sort_values(top_num, ascending=False).head(8)
                fig2 = px.pie(agg2, names=top_cat, values=top_num,
                              title=f"{top_num} by {top_cat}")
                st.plotly_chart(fig2, use_container_width=True)

            with c2:
                if len(num_cols2) >= 2:
                    fig3 = px.scatter(df2, x=num_cols2[0], y=num_cols2[1],
                                      color=cat_cols2[0] if cat_cols2 else None,
                                      title=f"{num_cols2[0]} vs {num_cols2[1]}",
                                      opacity=0.6)
                    st.plotly_chart(fig3, use_container_width=True)

        depth = st.radio("Analysis depth", ["Quick Overview", "Deep Dive"], horizontal=True)

        if st.button("Run Auto-Analysis", type="primary", key="btn2"):
            with st.spinner("AI analyst is reading your data..."):
                extra = (
                    "Go deep: include correlation insights, segment comparisons, outlier identification, "
                    "and a forecast or hypothesis for what happens next."
                    if depth == "Deep Dive" else
                    "Keep it concise — top patterns only."
                )

                prompt2 = f"""You are an expert data scientist and business analyst. Autonomously analyze this dataset and produce a full analyst report. {extra}

Dataset:
{df_context(df2, n_rows=50)}

Write the report in this structure:

## 1. Data Overview
What is this dataset about? What business domain? What time period?

## 2. Key Patterns Discovered
3–5 specific, data-backed patterns. Use exact numbers and percentages.

## 3. Anomalies & Outliers
Surprising findings, unusual values, or segments that behave differently.

## 4. Segment Performance
Break down at least 2 dimensions (e.g. region, category, customer type). Compare top vs bottom.

## 5. The Story (Narrative for CEO)
2 paragraphs written as a narrative. Tell the story the data is telling — past performance and what it implies.

## 6. Recommended Next Steps
5 specific actions ranked by expected impact.

Act like a real analyst — cite numbers, percentages, comparisons throughout."""

                try:
                    result2 = ask_groq(prompt2)
                    st.markdown("---")
                    st.markdown(result2)

                    st.download_button(
                        "Download Report as .txt",
                        data=result2,
                        file_name="auto_analyst_report.txt",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.error(f"Groq error: {e}")
