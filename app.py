import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Bank Customer Retention", layout="wide")


# 1. Generate Simple Banking Data (Cached so it runs fast)
@st.cache_data
def get_data():
    rng = np.random.default_rng(42)
    n = 1500

    df = pd.DataFrame({
        "Customer_ID": [f"CUST_{1000+i}" for i in range(n)],
        "Region": rng.choice(["North", "South", "West", "East"], n),
        "Age": rng.integers(22, 70, n),
        "Tenure_Months": rng.integers(3, 96, n),
        "Balance": np.round(rng.uniform(5000, 500000, n), 0),
        "Products": rng.choice([1, 2, 3], n, p=[0.5, 0.35, 0.15]),
        "App_Logins_Monthly": rng.integers(0, 30, n),
        "Support_Tickets": rng.choice([0, 1, 2, 3], n, p=[0.6, 0.25, 0.1, 0.05]),
    })

    # Simple realistic rule for past churn
    churn_score = (
        (df["App_Logins_Monthly"] < 5).astype(int) * 2
        + (df["Support_Tickets"] >= 2).astype(int) * 2
        + (df["Products"] == 1).astype(int)
        + (df["Balance"] < 30000).astype(int)
    )
    df["Churned"] = (churn_score + rng.integers(0, 3, n) >= 4).astype(int)

    # 2. Train a Fast Machine Learning Model (Random Forest)
    features = ["Age", "Tenure_Months", "Balance", "Products", "App_Logins_Monthly", "Support_Tickets"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(df[features], df["Churned"])

    # Predict Churn Risk % & Estimate Customer Value
    df["Churn_Risk_%"] = np.round(model.predict_proba(df[features])[:, 1] * 100, 1)
    df["Risk_Level"] = pd.cut(df["Churn_Risk_%"], bins=[-1, 35, 65, 100], labels=["Low", "Medium", "High"])
    df["Est_Value"] = np.round(df["Balance"] * 0.05 + df["Products"] * 2000, 0)

    # Simple Action Recommendation
    df["Recommended_Action"] = np.where(
        (df["Risk_Level"] == "High") & (df["Balance"] > 150000),
        "Priority Call + Fee Waiver",
        np.where(df["Risk_Level"] == "High", "Send Cashback / App Offer", "Standard Engagement"),
    )
    return df, model, features


df, model, features = get_data()

# --- DASHBOARD UI ---
st.title("Bank Customer Intelligence & Retention Analytics")

# Filter
region_filter = st.sidebar.multiselect("Select Region", df["Region"].unique(), default=df["Region"].unique())
filtered = df[df["Region"].isin(region_filter)]

# KPI Cards
c1, c2, c3 = st.columns(3)
c1.metric("Total Customers", f"{len(filtered):,}")
c2.metric("High-Risk Customers", f"{len(filtered[filtered['Risk_Level'] == 'High']):,}")
c3.metric("Balance at Risk", f"₹{filtered[filtered['Risk_Level'] == 'High']['Balance'].sum():,.0f}")

st.divider()

# Two Simple Charts
col1, col2 = st.columns(2)
with col1:
    st.subheader("Customers by Risk Level")
    fig1 = px.pie(filtered, names="Risk_Level", color="Risk_Level", color_discrete_map={"Low": "green", "Medium": "orange", "High": "red"})
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("What Drives Customer Churn? (Feature Importance)")
    imp_df = pd.DataFrame({"Feature": features, "Importance": model.feature_importances_}).sort_values("Importance")
    fig2 = px.bar(imp_df, x="Importance", y="Feature", orientation="h")
    st.plotly_chart(fig2, use_container_width=True)

# Action Table
st.subheader("Top At-Risk Customers to Contact")
top_risk = filtered.sort_values("Churn_Risk_%", ascending=False)[
    ["Customer_ID", "Region", "Balance", "App_Logins_Monthly", "Support_Tickets", "Churn_Risk_%", "Recommended_Action"]
].head(20)
st.dataframe(top_risk, use_container_width=True, hide_index=True)