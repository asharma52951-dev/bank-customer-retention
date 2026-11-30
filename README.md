# Bank Customer Intelligence & Retention Analytics

## Overview
An end-to-end machine learning and business intelligence pipeline designed to predict 90-day customer churn, explain individual attrition drivers using SHAP, and allocate retention budgets using a Customer Lifetime Value (CLV) prioritization matrix.

## Architecture
1. **Data Layer (`src/1_generate_data.py`):** Simulates 5,000 retail banking accounts with demographic, balance, product holding, digital login velocity, and monthly spend signals.
2. **Modeling & Explainability (`src/2_train_model.py`):** Engineers behavioral velocity ratios, trains a cost-sensitive XGBoost model evaluated on PR-AUC and F2-Score, computes SHAP reason codes, and segments customers into a 2x2 CLV-vs-Risk action matrix.
3. **Decision Dashboard (`src/3_dashboard.py`):** Interactive Streamlit dashboard enabling branch managers to filter by region, inspect CLV at risk, and export priority call lists.