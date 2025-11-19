# Deployment Guide - Unified Retail Forecasting & Analytics Engine

## Table of Contents
1. [Environment Setup](#environment-setup)
2. [Data Generation](#data-generation)
3. [Model Training](#model-training)
4. [Deployment Options](#deployment-options)
5. [Monitoring & Maintenance](#monitoring--maintenance)
6. [Troubleshooting](#troubleshooting)

---

## Environment Setup

### Prerequisites
- Python 3.9 or higher
- 8GB RAM minimum (16GB recommended)
- 10GB disk space

### Installation Steps

```bash
# 1. Clone repository
git clone <repository-url>
cd unified-retail-analytics

# 2. Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Install package in development mode
pip install -e .

# 5. Verify installation
python -c "import xgboost, pandas, fastapi; print('All dependencies installed successfully')"
```

### Environment Variables

Create a `.env` file in the project root:

```bash
# Optional: GenAI API Keys (for insights generation)
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here

# Database (if using external data sources)
DATABASE_URL=postgresql://user:password@localhost:5432/retail_db

# Model Registry (Azure/AWS)
AZURE_STORAGE_CONNECTION_STRING=your_connection_string
MODEL_REGISTRY_PATH=models/trained
```

---

## Data Generation

### Step 1: Generate Synthetic Data

```bash
# Generate demo dataset
python src/ingestion/data_loader.py --generate-synthetic

# Verify data
python src/ingestion/schema_validator.py
```

This creates:
- `data/synthetic/sales.csv` - Sales transactions
- `data/synthetic/pricing.csv` - Pricing history
- `data/synthetic/promotions.csv` - Promotional campaigns
- `data/synthetic/competitor.csv` - Competitor intelligence
- `data/synthetic/marketing.csv` - Marketing spend
- `data/synthetic/macro.csv` - Macroeconomic indicators

### Step 2: Validate Data Quality

```bash
# Run validation
python -c "
from src.ingestion.data_loader import DataLoader
from src.ingestion.schema_validator import SchemaValidator

loader = DataLoader()
datasets = loader.load_all_data()

validator = SchemaValidator()
results = validator.validate_all(datasets)
print(validator.generate_report())
"
```

---

## Model Training

### Option A: Using Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open and run:
notebooks/06_end_to_end_pipeline.ipynb
```

This notebook covers:
1. Data loading and preprocessing
2. Feature engineering (200+ features)
3. XGBoost training with cross-validation
4. Causal inference analysis
5. Prescriptive optimization
6. GenAI insights generation

### Option B: Using Python Scripts

```bash
# Train XGBoost forecaster
python src/forecasting/xgboost_forecaster.py

# Run causal analysis
python src/causal/uplift_model.py

# Generate recommendations
python src/prescriptive/optimizer.py
```

### Expected Training Time
- Dataset size: ~500K records
- Training time: 2-5 minutes (depending on hardware)
- Model size: ~50MB

---

## Deployment Options

### Option 1: FastAPI REST API (Recommended for Production)

#### Start the API Server

```bash
# Development mode (with auto-reload)
uvicorn src.api.fastapi_app:app --reload --host 0.0.0.0 --port 8000

# Production mode (with workers)
uvicorn src.api.fastapi_app:app --host 0.0.0.0 --port 8000 --workers 4
```

#### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Generate forecast
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "store_id": 1,
    "sku_id": 101,
    "forecast_horizon": 30,
    "include_causal": true,
    "include_prescriptive": true,
    "include_genai": false
  }'
```

#### API Documentation
Once running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

#### Docker Deployment

```bash
# Build image
docker build -t retail-analytics:latest .

# Run container
docker run -d -p 8000:8000 \
  -e OPENAI_API_KEY=your_key \
  -v $(pwd)/models:/app/models \
  retail-analytics:latest

# Check logs
docker logs -f <container_id>
```

#### Kubernetes Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: retail-analytics-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: retail-analytics
  template:
    metadata:
      labels:
        app: retail-analytics
    spec:
      containers:
      - name: api
        image: retail-analytics:latest
        ports:
        - containerPort: 8000
        env:
        - name: WORKERS
          value: "4"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1"
          limits:
            memory: "4Gi"
            cpu: "2"
```

### Option 2: Streamlit Interactive UI

```bash
# Install Streamlit
pip install streamlit

# Run app
streamlit run src/api/streamlit_app.py

# Custom port
streamlit run src/api/streamlit_app.py --server.port 8501
```

Access at: http://localhost:8501

Features:
- Interactive forecast visualization
- Store/SKU selector
- Real-time predictions
- Causal impact charts
- Recommendation dashboard

### Option 3: Command-Line Interface

```bash
# Basic forecast
python run_forecast.py --store-id 1 --sku-id 101 --horizon 30

# Full analysis with recommendations
python run_forecast.py --store-id 1 --sku-id 101 --horizon 30 --full-analysis

# Custom output directory
python run_forecast.py \
  --store-id 1 \
  --sku-id 101 \
  --horizon 30 \
  --full-analysis \
  --output-dir results/2025-01 \
  --verbose

# Batch processing
for store in {1..10}; do
  for sku in {101..150}; do
    python run_forecast.py --store-id $store --sku-id $sku --horizon 30 &
  done
  wait
done
```

### Option 4: Batch Processing with Airflow

```python
# dags/retail_forecast_dag.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

def run_forecast_task(**context):
    from src.forecasting.xgboost_forecaster import XGBoostForecaster
    # Your forecasting logic here
    pass

with DAG(
    'retail_forecast_daily',
    default_args={
        'owner': 'data-science',
        'retries': 2,
        'retry_delay': timedelta(minutes=5),
    },
    description='Daily retail sales forecasting',
    schedule_interval='0 2 * * *',  # 2 AM daily
    start_date=datetime(2025, 1, 1),
    catchup=False,
) as dag:
    
    forecast_task = PythonOperator(
        task_id='generate_forecasts',
        python_callable=run_forecast_task,
    )
```

---

## Azure Databricks Deployment

### Setup Databricks Cluster

```python
# Cluster configuration
{
  "cluster_name": "retail-analytics",
  "spark_version": "13.3.x-cpu-ml-scala2.12",
  "node_type_id": "Standard_DS3_v2",
  "num_workers": 4,
  "autoscale": {
    "min_workers": 2,
    "max_workers": 8
  },
  "spark_conf": {
    "spark.databricks.delta.preview.enabled": "true"
  }
}
```

### Upload Notebooks

1. Export notebooks from `notebooks/` folder
2. Import to Databricks workspace
3. Attach to cluster
4. Run in sequence

### Schedule Jobs

```python
# jobs/retail_forecast_job.json
{
  "name": "Retail_Forecast_Daily",
  "tasks": [
    {
      "task_key": "data_ingestion",
      "notebook_task": {
        "notebook_path": "/Workspace/notebooks/01_data_generation",
        "base_parameters": {}
      }
    },
    {
      "task_key": "feature_engineering",
      "depends_on": [{"task_key": "data_ingestion"}],
      "notebook_task": {
        "notebook_path": "/Workspace/notebooks/03_feature_engineering"
      }
    },
    {
      "task_key": "forecasting",
      "depends_on": [{"task_key": "feature_engineering"}],
      "notebook_task": {
        "notebook_path": "/Workspace/notebooks/04_forecasting_training"
      }
    }
  ],
  "schedule": {
    "quartz_cron_expression": "0 0 2 * * ?",
    "timezone_id": "America/Los_Angeles"
  }
}
```

---

## Monitoring & Maintenance

### Model Performance Monitoring

```python
# scripts/monitor_performance.py
import pandas as pd
from src.forecasting.xgboost_forecaster import XGBoostForecaster

def check_model_performance():
    """Monitor MAPE drift over time"""
    forecaster = XGBoostForecaster()
    forecaster.load_model("models/trained/xgboost_forecaster.pkl")
    
    # Get recent predictions vs actuals
    metrics = evaluate_recent_predictions()
    
    # Alert if MAPE > threshold
    if metrics['mape'] > 10.0:
        send_alert(f"Model degradation detected: MAPE = {metrics['mape']:.2f}%")
    
    return metrics

# Schedule with cron
# 0 3 * * * /path/to/venv/bin/python scripts/monitor_performance.py
```

### Data Drift Detection

```python
# scripts/detect_drift.py
from scipy.stats import ks_2samp

def detect_feature_drift(reference_df, current_df, threshold=0.05):
    """Detect distribution shifts in features"""
    drifted_features = []
    
    for col in reference_df.select_dtypes(include=['float64', 'int64']).columns:
        statistic, p_value = ks_2samp(reference_df[col], current_df[col])
        
        if p_value < threshold:
            drifted_features.append({
                'feature': col,
                'p_value': p_value,
                'statistic': statistic
            })
    
    return drifted_features

# Run weekly
drift_results = detect_feature_drift(train_data, production_data)
if drift_results:
    trigger_retraining()
```

### Retraining Triggers

```python
# scripts/retrain_model.py
def should_retrain():
    """Determine if model retraining is needed"""
    # Check 1: Performance degradation
    if current_mape > baseline_mape * 1.2:
        return True, "Performance degraded by 20%"
    
    # Check 2: Data drift detected
    if data_drift_score > 0.15:
        return True, "Significant data drift detected"
    
    # Check 3: Time-based (monthly)
    if days_since_training > 30:
        return True, "Scheduled monthly retraining"
    
    return False, "Model performance acceptable"

# Automated retraining
should_train, reason = should_retrain()
if should_train:
    logger.info(f"Triggering retraining: {reason}")
    retrain_pipeline()
```

### Logging Configuration

```python
# config/logging_config.py
import logging
from loguru import logger

# Configure loguru
logger.add(
    "logs/retail_analytics_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    compression="zip",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)

# Send errors to Slack/email
logger.add(
    send_slack_alert,
    level="ERROR",
    format="{message}"
)
```

---

## Troubleshooting

### Common Issues

#### 1. Import Errors

```bash
# Error: ModuleNotFoundError: No module named 'src'
# Solution: Install in development mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

#### 2. Memory Issues

```bash
# Error: MemoryError during training
# Solution: Reduce data size or use sampling
python -c "
from src.forecasting.xgboost_forecaster import XGBoostForecaster
# Reduce n_estimators in config
forecaster = XGBoostForecaster()
forecaster.config['forecasting']['xgboost']['n_estimators'] = 100
"
```

#### 3. API Timeout

```bash
# Error: Request timeout
# Solution: Increase timeout in config.yaml
api:
  timeout: 600  # 10 minutes
```

#### 4. Model Not Found

```bash
# Error: Model file not found
# Solution: Train model first
python src/forecasting/xgboost_forecaster.py

# Or download pre-trained model
wget https://your-model-registry.com/xgboost_forecaster.pkl -P models/trained/
```

### Debug Mode

```bash
# Enable verbose logging
export LOG_LEVEL=DEBUG

# Run with debug
python run_forecast.py --store-id 1 --sku-id 101 --verbose

# API debug mode
uvicorn src.api.fastapi_app:app --reload --log-level debug
```

### Performance Optimization

```python
# 1. Use batch predictions
predictions = forecaster.predict(X_batch)  # Not in loop

# 2. Cache feature engineering
from functools import lru_cache

@lru_cache(maxsize=128)
def get_features(store_id, sku_id):
    return engineer_features(df)

# 3. Use multiprocessing for batch jobs
from multiprocessing import Pool

def forecast_wrapper(args):
    store_id, sku_id = args
    return run_forecast(store_id, sku_id)

with Pool(processes=8) as pool:
    results = pool.map(forecast_wrapper, store_sku_pairs)
```

---

## Production Checklist

- [ ] Environment variables configured
- [ ] Database connections tested
- [ ] Models trained and validated (MAPE < 10%)
- [ ] API endpoints tested
- [ ] Monitoring dashboards set up
- [ ] Alert thresholds configured
- [ ] Backup strategy implemented
- [ ] Documentation updated
- [ ] Load testing completed
- [ ] Security audit passed
- [ ] Disaster recovery plan documented

---

## Support & Contacts

- **Technical Issues**: Create issue on GitHub
- **Model Performance**: data-science@uniops.com
- **Infrastructure**: devops@uniops.com
- **Business Questions**: analytics@uniops.com

---

**Version**: 1.0.0  
**Last Updated**: November 2025  
**Maintained By**: UniOps Data Science Team
