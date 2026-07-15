"""
AI & Tech Salary Explorer — Streamlit dashboard
Course project: Linear Regression on real aijobs.net salary data (CC0).

Run:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---------- page setup ----------
st.set_page_config(page_title="AI Salary Explorer", page_icon="📊", layout="wide")

SEN_LABELS = {1: "Entry", 2: "Mid", 3: "Senior", 4: "Executive"}
SIZE_LABELS = {1: "Small (<50)", 2: "Medium (50-250)", 3: "Large (>250)"}
ILS_PER_USD = 3.7  # update + document the date you set this

# ---------- data & model (cached) ----------
@st.cache_data
def load_data():
    import os
    if os.path.exists("jobs_data_MERGED.csv"):
        df = pd.read_csv("jobs_data_MERGED.csv")  # survey + collected Israeli postings
    else:
        df = pd.read_csv("jobs_data_REAL.csv")
        df["source"] = "aijobs_survey"
    return df

@st.cache_resource
def train_model(df: pd.DataFrame):
    feats_ord = ["seniority", "company_size_ord", "work_year"]
    feats_dum = ["is_ai_role", "remote", "hybrid"]
    X = df[feats_ord + feats_dum + ["region"]].copy()
    X = pd.get_dummies(X, columns=["region"], drop_first=True)
    y = df["salary_in_usd"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    metrics = {
        "R²": r2_score(y_te, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_te, y_pred)),
        "MAE": mean_absolute_error(y_te, y_pred),
    }
    return model, X.columns, metrics, (y_te, y_pred)

df = load_data()
model, model_cols, metrics, (y_te, y_pred) = train_model(df)

# ---------- header ----------
st.title("📊 AI & Tech Salary Explorer")
st.caption(
    "Real salary data: aijobs.net global survey (CC0, 2023–2025) + 35 collected Israeli "
    f"AI positions (2026) · {len(df):,} records · {df['job_title'].nunique()} real job "
    "titles · Linear Regression course project"
)

# ---------- sidebar filters ----------
st.sidebar.header("Filter the data")
regions = st.sidebar.multiselect(
    "Region", sorted(df["region"].unique()), default=sorted(df["region"].unique())
)
sen_range = st.sidebar.select_slider(
    "Seniority", options=[1, 2, 3, 4], value=(1, 4),
    format_func=lambda v: SEN_LABELS[v],
)
ai_filter = st.sidebar.radio("Role type", ["All", "AI roles only", "Non-AI only"])
sources = st.sidebar.multiselect(
    "Data source", sorted(df["source"].unique()), default=sorted(df["source"].unique()),
    help="aijobs_survey = global reported salaries (2023-2025) · "
         "collected_IL = 35 Israeli AI positions collected for this project (2026)",
)
title_query = st.sidebar.text_input("Search job title", placeholder="e.g. Machine Learning")

mask = (
    df["region"].isin(regions)
    & df["seniority"].between(sen_range[0], sen_range[1])
    & df["source"].isin(sources)
)
if ai_filter == "AI roles only":
    mask &= df["is_ai_role"] == 1
elif ai_filter == "Non-AI only":
    mask &= df["is_ai_role"] == 0
if title_query:
    mask &= df["job_title"].str.contains(title_query, case=False, na=False)

d = df[mask]
st.sidebar.markdown(f"**{len(d):,}** records selected")

if d.empty:
    st.warning("No records match these filters. Widen the selection in the sidebar.")
    st.stop()

# ---------- tabs ----------
tab_explore, tab_model, tab_predict = st.tabs(
    ["🔍 Explore the data", "📈 Model performance", "🎯 Salary predictor"]
)

# ===== TAB 1: EXPLORE =====
with tab_explore:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median salary", f"${d['salary_in_usd'].median():,.0f}")
    c2.metric("Average salary", f"${d['salary_in_usd'].mean():,.0f}")
    ai_share = d["is_ai_role"].mean()
    c3.metric("AI roles share", f"{ai_share:.0%}")
    prem = (
        d[d.is_ai_role == 1]["salary_in_usd"].median()
        - d[d.is_ai_role == 0]["salary_in_usd"].median()
        if d["is_ai_role"].nunique() == 2 else np.nan
    )
    c4.metric("AI premium (median)", "—" if np.isnan(prem) else f"${prem:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Salary distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(d["salary_in_usd"], bins=40, color="#4C72B0")
        ax.set_xlabel("Salary (USD/year)")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Top 10 job titles (by count)")
        top = d["job_title"].value_counts().head(10)
        st.dataframe(
            d[d.job_title.isin(top.index)]
            .groupby("job_title")["salary_in_usd"]
            .agg(count="size", median_salary="median")
            .sort_values("count", ascending=False)
            .style.format({"median_salary": "${:,.0f}"}),
            width='stretch',
        )

    with right:
        st.subheader("Salary by seniority")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=d.assign(level=d.seniority.map(SEN_LABELS)),
            x="level", y="salary_in_usd",
            order=[SEN_LABELS[i] for i in sorted(d.seniority.unique())],
            ax=ax, color="#55A868",
        )
        ax.set_xlabel("")
        ax.set_ylabel("Salary (USD/year)")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Median salary by region")
        st.bar_chart(
            d.groupby("region")["salary_in_usd"].median().sort_values(ascending=False)
        )

    with st.expander("Browse the raw records"):
        st.dataframe(d, width='stretch', height=350)

# ===== TAB 2: MODEL =====
with tab_model:
    st.subheader("Test-set performance (trained once on the full dataset)")
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{metrics['R²']:.3f}")
    m2.metric("RMSE", f"${metrics['RMSE']:,.0f}")
    m3.metric("MAE", f"${metrics['MAE']:,.0f}")

    st.info(
        "An R² around 0.2–0.4 is expected and honest for real salary data: people with "
        "identical observable features earn very different salaries (company, negotiation, "
        "equity, individual skill). Housing data has sqft_living; salaries have no such "
        "single dominant feature here."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Predicted vs actual (test set)")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_te, y_pred, alpha=0.15, color="#4C72B0")
        lims = [min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())]
        ax.plot(lims, lims, "r--")
        ax.set_xlabel("Actual salary (USD)")
        ax.set_ylabel("Predicted salary (USD)")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Coefficients (what moves salary?)")
        coefs = (
            pd.Series(model.coef_, index=model_cols)
            .sort_values(key=abs, ascending=True)
        )
        fig, ax = plt.subplots(figsize=(6, 6))
        colors = ["#C44E52" if v < 0 else "#55A868" for v in coefs]
        ax.barh(coefs.index, coefs.values, color=colors)
        ax.set_xlabel("Effect on yearly salary (USD), all else equal")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Read: each seniority step and being an AI role add to predicted salary; "
            "region coefficients are relative to the dropped baseline region."
        )

# ===== TAB 3: PREDICT =====
with tab_predict:
    st.subheader("Predict a salary for a new position")
    st.caption("This is the 'new observation' part of the exercise — set realistic values.")

    c1, c2, c3 = st.columns(3)
    with c1:
        p_sen = st.selectbox("Seniority", [1, 2, 3, 4], index=2,
                             format_func=lambda v: SEN_LABELS[v])
        p_size = st.selectbox("Company size", [1, 2, 3], index=1,
                              format_func=lambda v: SIZE_LABELS[v])
    with c2:
        p_region = st.selectbox("Region", sorted(df["region"].unique()),
                                index=sorted(df["region"].unique()).index("IL")
                                if "IL" in df["region"].unique() else 0)
        p_year = st.selectbox("Work year", sorted(df["work_year"].unique()),
                              index=len(df["work_year"].unique()) - 1)
    with c3:
        p_ai = st.toggle("AI / ML role", value=True)
        p_mode = st.radio("Work mode", ["On-site", "Hybrid", "Remote"], index=1,
                          horizontal=True)

    row = pd.DataFrame([{
        "seniority": p_sen,
        "company_size_ord": p_size,
        "work_year": p_year,
        "is_ai_role": int(p_ai),
        "remote": int(p_mode == "Remote"),
        "hybrid": int(p_mode == "Hybrid"),
        "region": p_region,
    }])
    row = pd.get_dummies(row, columns=["region"], drop_first=False)
    row = row.reindex(columns=model_cols, fill_value=0)
    pred = float(model.predict(row)[0])

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted yearly salary", f"${pred:,.0f}")
    r2.metric("≈ Monthly (ILS)", f"₪{pred * ILS_PER_USD / 12:,.0f}",
              help=f"At {ILS_PER_USD} ILS/USD — update the rate in the code and note the date.")
    r3.metric("Typical error band (±MAE)",
              f"${pred - metrics['MAE']:,.0f} – ${pred + metrics['MAE']:,.0f}")

    # sanity check vs similar real records
    similar = df[(df["seniority"] == p_sen) & (df["is_ai_role"] == int(p_ai))
                 & (df["region"] == p_region)]
    if len(similar) >= 5:
        st.success(
            f"Sanity check: {len(similar)} real records with the same seniority, role type "
            f"and region have a median of **${similar['salary_in_usd'].median():,.0f}**."
        )
    else:
        st.warning(
            f"Only {len(similar)} similar real records exist for this combination — "
            "the prediction here relies on extrapolation, so treat it with extra caution "
            "(this is especially true for IL, which has very few survey rows)."
        )

st.divider()
st.caption(
    "Data: aijobs.net salary survey (public domain, CC0) via github.com/foorilla/"
    "ai-jobs-net-salaries · Model: scikit-learn LinearRegression · "
    "Built as part of the TLV University AI-for-Developers course."
)
