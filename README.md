Unified Retail Forecasting & Causal Analytics Engine is an enterprise-ready analytics platform designed to solve end-to-end retail demand challenges using XGBoost time series forecasting, causal inference, and prescriptive optimization.
Built with a modular Python architecture, the engine integrates sales, pricing, promotions, and external market indicators to generate diagnostic insights, multi-step forecasts, and data-driven recommendations for pricing and promotional planning.

The system automates the entire workflow — from ingestion and feature engineering to forecasting and prescriptive analytics — and includes an optional GenAI insights layer to transform model outputs into business-friendly explanations.

🔍 What This Project Does

Performs multi-step demand forecasting using XGBoost with lag features, rolling windows, and seasonal indicators.

Identifies key sales drivers through diagnostic analytics, trend decomposition, and anomaly detection.

Uses causal inference (DoWhy/EconML) to estimate:

price elasticity,

promotion uplift,

counterfactual outcomes,

“what-if” marketing scenarios.

Provides prescriptive recommendations including optimal pricing, promo decisions, and inventory planning.

Generates natural-language insights via a GenAI agent for business stakeholders.

Supports optional deployment via FastAPI, Streamlit, or CLI tools.

🏗 Key Features

XGBoost-based time series forecasting with sliding-window CV

Automated feature engineering for retail datasets

Promotion & pricing causal impact modeling

Uplift modeling and counterfactual simulations

Prescriptive pricing & inventory recommendations

GenAI-powered insight summaries

Fully modular, scalable codebase with clean architecture

Azure/Databricks-ready design (Delta Lake, notebooks, pipelines)

📂 Project Structure

ingestion/ – Data loading, schema validation

preprocessing/ – Cleaning, merging, transformations

features/ – Lag, rolling, retail-specific feature builders

forecasting/ – XGBoost forecaster + tuning

causal/ – DoWhy/EconML elasticity & uplift models

prescriptive/ – Optimization and decision logic

agent/ – GenAI-based insight generator

api/ – Optional FastAPI endpoint

🚀 Ideal For

Retail demand forecasting

Price/promo optimization

Causal decision intelligence

Scalable enterprise analytics

Building end-to-end ML pipelines

This project demonstrates the practical application of diagnostic, predictive, and prescriptive analytics required in modern retail and FMCG data science roles — especially relevant to Unilever UniOps and enterprise analytics teams.
