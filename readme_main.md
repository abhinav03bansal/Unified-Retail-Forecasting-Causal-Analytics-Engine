# Unified Retail Forecasting & Causal Analytics Engine

## Executive Summary
Enterprise-grade retail analytics platform delivering diagnostic, predictive, and prescriptive insights through advanced time series forecasting, causal inference, and GenAI-powered analysis.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA LAKE (Azure)                         │
│  Raw Zone → Curated Zone → Feature Store → Model Registry       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    INGESTION LAYER                               │
│  - Sales Data       - Pricing Data      - Promotions            │
│  - Competitor Data  - Marketing Spend   - Macro Indicators      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                 PREPROCESSING & FEATURE ENGINEERING              │
│  - Schema Validation    - Missing Value Handling                │
│  - Lag Features         - Rolling Aggregations                  │
│  - Holiday Flags        - Seasonality Extraction                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      MODELING LAYER                              │
│  ┌──────────────────┐  ┌──────────────────┐                    │
│  │   XGBoost TS     │  │ Causal Inference │                    │
│  │   Forecasting    │  │  (DoWhy/EconML)  │                    │
│  │  - Multi-step    │  │  - Uplift Models │                    │
│  │  - CV tuning     │  │  - Elasticity    │                    │
│  └──────────────────┘  └──────────────────┘                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   PRESCRIPTIVE ANALYTICS                         │
│  - Optimal Pricing  - Promo Recommendations                     │
│  - Inventory Planning - Revenue Optimization                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     GENAI INSIGHT AGENT                          │
│  - Forecast Explanation  - Anomaly Detection                    │
│  - Root Cause Analysis   - Business Summaries                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DEPLOYMENT OPTIONS                            │
│  FastAPI Endpoint  |  Streamlit UI  |  CLI Tool                 │
└─────────────────────────────────────────────────────────────────┘
```

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Data Processing | Python 3.9+, Pandas, NumPy |
| Feature Engineering | Scikit-learn, Statsmodels |
| Forecasting | XGBoost, Optuna |
| Causal Inference | DoWhy, EconML |
| GenAI | OpenAI/Anthropic API |
| Visualization | Matplotlib, Seaborn |
| API | FastAPI (optional) |
| UI | Streamlit (optional) |
| Orchestration | Databricks/Azure |

## Directory Structure

```
unified-retail-analytics/
├── data/
│   ├── raw/                    # Raw ingested data
│   ├── processed/              # Cleaned & transformed data
│   ├── features/               # Feature store
│   └── synthetic/              # Generated sample data
├── src/
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   └── schema_validator.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaner.py
│   │   └── merger.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── time_features.py
│   │   ├── lag_features.py
│   │   └── retail_features.py
│   ├── forecasting/
│   │   ├── __init__.py
│   │   ├── xgboost_forecaster.py
│   │   └── cv_tuner.py
│   ├── causal/
│   │   ├── __init__.py
│   │   ├── uplift_model.py
│   │   └── elasticity.py
│   ├── prescriptive/
│   │   ├── __init__.py
│   │   └── optimizer.py
│   ├── agent/
│   │   ├── __init__.py
│   │   └── insight_generator.py
│   └── api/
│       ├── __init__.py
│       └── fastapi_app.py
├── notebooks/
│   ├── 01_data_generation.ipynb
│   ├── 02_eda_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_forecasting_training.ipynb
│   ├── 05_causal_analysis.ipynb
│   └── 06_end_to_end_pipeline.ipynb
├── models/
│   └── trained/                # Serialized models
├── outputs/
│   ├── forecasts/
│   ├── recommendations/
│   └── visualizations/
├── config/
│   └── config.yaml
├── tests/
│   └── test_*.py
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

```bash
# Clone repository
git clone <repo-url>
cd unified-retail-analytics

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: Install in development mode
pip install -e .
```

## Quick Start

### 1. Generate Synthetic Data
```bash
python src/ingestion/data_loader.py --generate-synthetic
```

### 2. Run End-to-End Pipeline
```bash
python -m src.forecasting.xgboost_forecaster --config config/config.yaml
```

### 3. Start API (Option A)
```bash
uvicorn src.api.fastapi_app:app --reload --port 8000
```

### 4. Launch Streamlit UI (Option B)
```bash
streamlit run src/api/streamlit_app.py
```

### 5. CLI Mode (Option C)
```bash
python -m src.prescriptive.optimizer --store-id 1 --sku-id 101
```

## Key Features

### 1. Diagnostic Analytics
- **Root Cause Analysis**: Identify drivers of sales variance
- **Anomaly Detection**: Statistical outlier detection with confidence intervals
- **Trend Decomposition**: Seasonality, trend, and residual components
- **Correlation Heatmaps**: Cross-feature impact analysis

### 2. Predictive Analytics
- **XGBoost Time Series Forecasting**
  - Multi-step ahead predictions (7, 14, 30 days)
  - Sliding window cross-validation
  - Hyperparameter optimization (Optuna)
  - Feature importance ranking
- **Performance Metrics**
  - RMSE, MAPE, SMAPE
  - Directional accuracy
  - Coverage probability

### 3. Causal Inference
- **Price Elasticity Estimation**: IV regression, OLS
- **Promotion Uplift Modeling**: Treatment effect estimation
- **Marketing ROI**: Causal impact analysis
- **Counterfactual Simulation**: "What-if" scenario testing

### 4. Prescriptive Analytics
- **Optimal Pricing**: Revenue-maximizing price points
- **Promotion Planning**: ROI-driven campaign scheduling
- **Inventory Optimization**: Safety stock + demand-driven replenishment
- **Revenue Forecasting**: Expected value calculations

### 5. GenAI Insights
- **Natural Language Explanations**: Auto-generated summaries
- **Anomaly Interpretation**: Context-aware alerting
- **Executive Dashboards**: Business-ready narratives
- **Recommendation Reasoning**: Transparent decision support

## API Documentation

### FastAPI Endpoints

#### POST /predict
Generate forecast and recommendations for a store-SKU combination.

**Request:**
```json
{
  "store_id": 1,
  "sku_id": 101,
  "forecast_horizon": 30,
  "include_causal": true,
  "include_prescriptive": true
}
```

**Response:**
```json
{
  "forecast": {
    "dates": ["2025-01-01", "2025-01-02", ...],
    "predictions": [120.5, 125.3, ...],
    "lower_bound": [110.2, 115.1, ...],
    "upper_bound": [130.8, 135.5, ...]
  },
  "metrics": {
    "rmse": 8.45,
    "mape": 6.2,
    "smape": 5.8
  },
  "causal_insights": {
    "price_elasticity": -1.35,
    "promo_uplift": 0.085,
    "competitor_impact": 0.042
  },
  "recommendations": {
    "optimal_price": 19.99,
    "promo_recommendation": "run",
    "expected_uplift_percent": 8.5,
    "recommended_inventory": 3500
  },
  "genai_insights": {
    "summary": "Sales expected to increase 12% due to...",
    "top_drivers": ["promotional_event", "competitor_price_drop", ...],
    "anomalies": []
  }
}
```

## Configuration

Edit `config/config.yaml`:

```yaml
data:
  raw_path: "data/raw"
  processed_path: "data/processed"
  train_split: 0.8

features:
  lag_periods: [1, 7, 14, 30]
  rolling_windows: [7, 14, 30]
  include_holidays: true

forecasting:
  model: "xgboost"
  horizon: 30
  cv_folds: 5
  hyperparameter_tuning: true

causal:
  treatment_col: "promotion_active"
  outcome_col: "sales"
  confounders: ["price", "competitor_price", "marketing_spend"]

prescriptive:
  optimization_metric: "revenue"
  constraints:
    min_price: 5.0
    max_price: 50.0
    min_inventory: 100

genai:
  provider: "openai"  # or "anthropic"
  model: "gpt-4"
  temperature: 0.3
```

## Performance Benchmarks

| Metric | Value |
|--------|-------|
| Training Time (10K samples) | ~45 seconds |
| Inference Time (30-day forecast) | ~0.3 seconds |
| API Response Time (p95) | <500ms |
| Forecast MAPE | 5-8% |
| Causal ATE Estimation Error | <3% |

## Development Workflow

1. **Data Ingestion**: `src/ingestion/data_loader.py`
2. **Feature Engineering**: `src/features/retail_features.py`
3. **Model Training**: `notebooks/04_forecasting_training.ipynb`
4. **Hyperparameter Tuning**: `src/forecasting/cv_tuner.py`
5. **Model Registry**: Save to `models/trained/`
6. **Deployment**: FastAPI/Streamlit/CLI
7. **Monitoring**: Track drift, retrain triggers

## Testing

```bash
# Run all tests
pytest tests/

# With coverage
pytest --cov=src tests/

# Specific module
pytest tests/test_forecasting.py
```

## Model Retraining

```bash
# Weekly batch retraining
python src/forecasting/xgboost_forecaster.py --retrain --save-model

# Trigger-based retraining (performance degradation)
python scripts/monitor_drift.py --threshold 0.15
```

## Monitoring & Logging

- **Model Drift**: Track prediction accuracy over time
- **Data Quality**: Schema validation on each ingestion
- **Performance Metrics**: Log RMSE/MAPE per forecast cycle
- **System Health**: API latency, memory usage

## Security Considerations

- API key authentication for `/predict` endpoint
- Input validation & sanitization
- Rate limiting (100 req/min)
- PII data encryption at rest
- Audit logging for all predictions

## Roadmap

- [ ] Real-time streaming inference (Kafka integration)
- [ ] Multi-store hierarchical forecasting
- [ ] Deep learning models (LSTM, Transformer)
- [ ] AutoML pipeline (AutoGluon)
- [ ] A/B testing framework
- [ ] Explainability dashboard (SHAP integration)

## License

Proprietary - UniOps Internal Use Only

## Contact

Data Science Team | analytics@uniops.com

---

**Version**: 1.0.0  
**Last Updated**: November 2025  
**Maintained By**: UniOps Data Science Team
