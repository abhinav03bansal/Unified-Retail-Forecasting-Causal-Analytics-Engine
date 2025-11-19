"""
End-to-End Retail Analytics Pipeline
Complete workflow from data generation to insights

This notebook demonstrates:
1. Data generation and validation
2. Feature engineering
3. XGBoost forecasting
4. Causal inference
5. Prescriptive optimization
6. GenAI insights
7. Visualization
"""

# %%
# Import libraries
import sys
sys.path.append('..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("Libraries imported successfully")

# %%
# ============================================================================
# STEP 1: DATA GENERATION AND LOADING
# ============================================================================
print("\n" + "="*80)
print("STEP 1: DATA GENERATION AND LOADING")
print("="*80)

from src.ingestion.data_loader import DataLoader
from src.ingestion.schema_validator import SchemaValidator

# Initialize loader
loader = DataLoader()

# Generate synthetic data
print("\nGenerating synthetic retail data...")
datasets = loader.generate_synthetic_data()

print(f"\nDatasets generated:")
for name, df in datasets.items():
    print(f"  - {name}: {len(df):,} records, {len(df.columns)} columns")

# Validate data quality
validator = SchemaValidator()
validation_results = validator.validate_all(datasets)

print("\n" + validator.generate_report())

# %%
# ============================================================================
# STEP 2: DATA PREPROCESSING AND MERGING
# ============================================================================
print("\n" + "="*80)
print("STEP 2: DATA PREPROCESSING AND MERGING")
print("="*80)

from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.merger import DataMerger

# Clean datasets
cleaner = DataCleaner()
cleaned_datasets = {}

for name, df in datasets.items():
    print(f"\nCleaning {name} data...")
    cleaned_df = cleaner.clean_pipeline(df, remove_outliers=True, 
                                       outlier_columns=['sales', 'price'] if name in ['sales', 'pricing'] else None)
    cleaned_datasets[name] = cleaned_df
    print(f"  Original: {len(df)} → Cleaned: {len(cleaned_df)} records")

# Merge all data sources
merger = DataMerger()
df_unified = merger.create_unified_dataset(cleaned_datasets, save=True)

print(f"\nUnified dataset created:")
print(f"  Shape: {df_unified.shape}")
print(f"  Date range: {df_unified['date'].min()} to {df_unified['date'].max()}")
print(f"  Stores: {df_unified['store_id'].nunique()}")
print(f"  SKUs: {df_unified['sku_id'].nunique()}")

# %%
# Display sample data
print("\nSample unified data:")
print(df_unified.head(10))

print("\nColumn summary:")
print(df_unified.dtypes)

# %%
# ============================================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================================
print("\n" + "="*80)
print("STEP 3: FEATURE ENGINEERING")
print("="*80)

from src.features.time_features import TimeFeatureEngineer
from src.features.lag_features import LagFeatureEngineer
from src.features.retail_features import RetailFeatureEngineer

# Time features
print("\nCreating time-based features...")
time_eng = TimeFeatureEngineer(country="US")
df_with_time = time_eng.create_all_time_features(df_unified)
print(f"  Added {len(df_with_time.columns) - len(df_unified.columns)} time features")

# Lag features
print("\nCreating lag and rolling features...")
lag_eng = LagFeatureEngineer()
df_with_lags = lag_eng.create_all_lag_features(df_with_time, target_col='sales')
print(f"  Added {len(df_with_lags.columns) - len(df_with_time.columns)} lag features")

# Retail features
print("\nCreating retail-specific features...")
retail_eng = RetailFeatureEngineer()
df_final = retail_eng.create_all_retail_features(df_with_lags)
print(f"  Added {len(df_final.columns) - len(df_with_lags.columns)} retail features")

print(f"\nFinal feature count: {len(df_final.columns)}")
print(f"Total records: {len(df_final):,}")

# %%
# Save featured data
output_path = Path("../data/features")
output_path.mkdir(parents=True, exist_ok=True)
df_final.to_csv(output_path / "retail_features.csv", index=False)
print(f"\nFeatured data saved to {output_path / 'retail_features.csv'}")

# %%
# ============================================================================
# STEP 4: EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("STEP 4: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Select one store-SKU for detailed analysis
store_id = 1
sku_id = 101

df_subset = df_final[(df_final['store_id'] == store_id) & 
                     (df_final['sku_id'] == sku_id)].copy()

print(f"\nAnalyzing Store {store_id}, SKU {sku_id}")
print(f"Records: {len(df_subset)}")
print(f"Date range: {df_subset['date'].min()} to {df_subset['date'].max()}")

# %%
# Plot sales trend
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Sales over time
axes[0, 0].plot(df_subset['date'], df_subset['sales'], alpha=0.7)
axes[0, 0].set_title('Sales Trend')
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('Sales')
axes[0, 0].grid(True, alpha=0.3)

# Sales distribution
axes[0, 1].hist(df_subset['sales'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Sales Distribution')
axes[0, 1].set_xlabel('Sales')
axes[0, 1].set_ylabel('Frequency')

# Price vs Sales
axes[1, 0].scatter(df_subset['price'], df_subset['sales'], alpha=0.5)
axes[1, 0].set_title('Price vs Sales')
axes[1, 0].set_xlabel('Price')
axes[1, 0].set_ylabel('Sales')
axes[1, 0].grid(True, alpha=0.3)

# Promotion impact
promo_sales = df_subset[df_subset['promotion_active'] == 1]['sales']
no_promo_sales = df_subset[df_subset['promotion_active'] == 0]['sales']

axes[1, 1].boxplot([no_promo_sales, promo_sales], labels=['No Promo', 'With Promo'])
axes[1, 1].set_title('Promotion Impact on Sales')
axes[1, 1].set_ylabel('Sales')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/visualizations/eda_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nEDA plots saved")

# %%
# ============================================================================
# STEP 5: TIME SERIES FORECASTING WITH XGBOOST
# ============================================================================
print("\n" + "="*80)
print("STEP 5: TIME SERIES FORECASTING WITH XGBOOST")
print("="*80)

from src.forecasting.xgboost_forecaster import XGBoostForecaster

# Initialize forecaster
forecaster = XGBoostForecaster()

# Train-test split (80-20)
train_size = int(len(df_subset) * 0.8)
df_train = df_subset.iloc[:train_size]
df_test = df_subset.iloc[train_size:]

print(f"\nTrain size: {len(df_train)}")
print(f"Test size: {len(df_test)}")

# Prepare features
X_train, y_train = forecaster.prepare_features_target(df_train, target_col='sales')
X_test, y_test = forecaster.prepare_features_target(df_test, target_col='sales')

print(f"\nFeature matrix shape: {X_train.shape}")
print(f"Features: {len(forecaster.feature_names)}")

# %%
# Train model
print("\nTraining XGBoost model...")
metrics = forecaster.train(X_train, y_train, X_test, y_test)

print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print("\nTraining Metrics:")
for metric, value in metrics['train'].items():
    print(f"  {metric.upper()}: {value:.4f}")

print("\nValidation Metrics:")
for metric, value in metrics['validation'].items():
    print(f"  {metric.upper()}: {value:.4f}")

# %%
# Generate predictions
y_train_pred = forecaster.predict(X_train)
y_test_pred = forecaster.predict(X_test)

# Plot predictions
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Training predictions
axes[0].scatter(y_train, y_train_pred, alpha=0.5)
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
            'r--', lw=2, label='Perfect Prediction')
axes[0].set_title('Training Set: Actual vs Predicted')
axes[0].set_xlabel('Actual Sales')
axes[0].set_ylabel('Predicted Sales')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Test predictions
axes[1].scatter(y_test, y_test_pred, alpha=0.5)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
            'r--', lw=2, label='Perfect Prediction')
axes[1].set_title('Test Set: Actual vs Predicted')
axes[1].set_xlabel('Actual Sales')
axes[1].set_ylabel('Predicted Sales')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/visualizations/forecast_predictions.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
# Feature importance
forecaster.plot_feature_importance(top_n=20, 
    save_path='../outputs/visualizations/feature_importance.png')

print("\nFeature importance plot saved")

# %%
# Multi-step forecast
print("\nGenerating 30-day forecast...")
forecast_horizon = 30
forecast_df = forecaster.predict_multistep(df_subset, forecast_horizon)

print(forecast_df.head(10))

# Plot forecast
plt.figure(figsize=(15, 6))

# Historical
plt.plot(range(len(df_subset)), df_subset['sales'].values, 
        label='Historical', alpha=0.7)

# Forecast
forecast_start = len(df_subset)
forecast_range = range(forecast_start, forecast_start + forecast_horizon)
plt.plot(forecast_range, forecast_df['prediction'].values, 
        'r--', label='Forecast', linewidth=2)

plt.axvline(x=forecast_start, color='black', linestyle=':', alpha=0.5)
plt.title(f'30-Day Sales Forecast (Store {store_id}, SKU {sku_id})')
plt.xlabel('Days')
plt.ylabel('Sales')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/visualizations/multistep_forecast.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
# ============================================================================
# STEP 6: CAUSAL INFERENCE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("STEP 6: CAUSAL INFERENCE ANALYSIS")
print("="*80)

from src.causal.uplift_model import CausalAnalyzer

# Initialize analyzer
causal_analyzer = CausalAnalyzer()

# Promotion uplift
print("\nEstimating promotion uplift...")
uplift_results = causal_analyzer.estimate_promotion_uplift(
    df_subset,
    treatment_col='promotion_active',
    outcome_col='sales',
    confounders=['price', 'day_of_week', 'is_holiday', 'marketing_spend']
)

print("\n" + "="*60)
print("PROMOTION UPLIFT ANALYSIS")
print("="*60)
for key, value in uplift_results.items():
    print(f"  {key}: {value}")

# %%
# Price elasticity
print("\nEstimating price elasticity...")
elasticity_results = causal_analyzer.estimate_price_elasticity(
    df_subset,
    price_col='price',
    sales_col='sales',
    method='log_log'
)

print("\n" + "="*60)
print("PRICE ELASTICITY ANALYSIS")
print("="*60)
for key, value in elasticity_results.items():
    print(f"  {key}: {value}")

# %%
# Marketing ROI
print("\nEstimating marketing ROI...")
roi_results = causal_analyzer.estimate_marketing_roi(
    df_subset,
    spend_col='marketing_spend',
    sales_col='sales',
    lag_days=7
)

print("\n" + "="*60)
print("MARKETING ROI ANALYSIS")
print("="*60)
for key, value in roi_results.items():
    print(f"  {key}: {value}")

# %%
# ============================================================================
# STEP 7: PRESCRIPTIVE ANALYTICS
# ============================================================================
print("\n" + "="*80)
print("STEP 7: PRESCRIPTIVE ANALYTICS")
print("="*80)

from src.prescriptive.optimizer import PrescriptiveOptimizer

# Initialize optimizer
optimizer = PrescriptiveOptimizer()

# Get current state
current_state = {
    'price': df_subset['price'].iloc[-1],
    'cost': df_subset['cost'].iloc[-1],
    'sales': df_subset['sales'].iloc[-1],
    'margin': df_subset['price'].iloc[-1] - df_subset['cost'].iloc[-1],
    'inventory': 500,
    'days_since_promo': (df_subset['days_since_promo'].iloc[-1] 
                        if 'days_since_promo' in df_subset.columns else 30),
    'promo_cost': 800.0
}

# Causal insights
causal_insights = {
    'price_elasticity': elasticity_results.get('elasticity', -1.2),
    'promotion_uplift': uplift_results.get('ate_pct', 15) / 100
}

# Generate comprehensive recommendation
print("\nGenerating prescriptive recommendations...")
recommendation = optimizer.generate_comprehensive_recommendation(
    forecast=forecast_df,
    current_state=current_state,
    causal_insights=causal_insights
)

print("\n" + "="*60)
print("PRESCRIPTIVE RECOMMENDATIONS")
print("="*60)

print("\n PRICING:")
for key, value in recommendation['pricing'].items():
    print(f"    {key}: {value}")

print("\n PROMOTION:")
for key, value in recommendation['promotion'].items():
    print(f"    {key}: {value}")

print("\n INVENTORY:")
for key, value in recommendation['inventory'].items():
    print(f"    {key}: {value}")

print("\n ACTION PRIORITIES:")
for priority in recommendation['action_priority']:
    print(f"    • {priority}")

# %%
# ============================================================================
# STEP 8: GENAI INSIGHTS
# ============================================================================
print("\n" + "="*80)
print("STEP 8: GENAI INSIGHTS")
print("="*80)

from src.agent.insight_generator import InsightGenerator

# Initialize generator
insight_gen = InsightGenerator()

# Generate forecast summary
print("\nGenerating forecast insights...")
forecast_data = {
    'horizon': forecast_horizon,
    'avg_prediction': forecast_df['prediction'].mean(),
    'trend': 'increasing' if forecast_df['prediction'].iloc[-1] > forecast_df['prediction'].iloc[0] else 'decreasing',
    'vs_historical_pct': (forecast_df['prediction'].mean() - df_subset['sales'].mean()) / df_subset['sales'].mean() * 100,
    'mape': metrics['validation']['mape']
}

historical_data = {
    'avg_sales': df_subset['sales'].mean()
}

summary = insight_gen.generate_forecast_summary(forecast_data, historical_data)

print("\n" + "="*60)
print("FORECAST INSIGHTS")
print("="*60)
print(summary)

# %%
# Anomaly detection
print("\nDetecting anomalies...")
anomaly_results = insight_gen.detect_and_explain_anomalies(df_subset)

print("\n" + "="*60)
print("ANOMALY DETECTION")
print("="*60)
print(f"Anomalies detected: {anomaly_results['anomaly_count']}")
print(f"\n{anomaly_results['summary']}")

if len(anomaly_results['anomalies']) > 0:
    print("\nTop anomalies:")
    for anom in anomaly_results['anomalies'][:5]:
        print(f"  Date: {anom['date']}, Sales: {anom['sales']:.2f}, "
              f"Deviation: {anom['deviation_pct']:.1f}%")

# %%
# ============================================================================
# STEP 9: SAVE RESULTS
# ============================================================================
print("\n" + "="*80)
print("STEP 9: SAVE RESULTS")
print("="*80)

# Save model
model_path = Path("../models/trained")
model_path.mkdir(parents=True, exist_ok=True)
forecaster.save_model(str(model_path / "xgboost_forecaster.pkl"))
print(f"\nModel saved to {model_path / 'xgboost_forecaster.pkl'}")

# Save forecast
forecast_path = Path("../outputs/forecasts")
forecast_path.mkdir(parents=True, exist_ok=True)
forecast_df.to_csv(forecast_path / f"forecast_store{store_id}_sku{sku_id}.csv", index=False)
print(f"Forecast saved to {forecast_path}")

# Save recommendation
import json
recommendation_path = Path("../outputs/recommendations")
recommendation_path.mkdir(parents=True, exist_ok=True)
with open(recommendation_path / f"recommendation_store{store_id}_sku{sku_id}.json", 'w') as f:
    json.dump(recommendation, f, indent=2)
print(f"Recommendation saved to {recommendation_path}")

# %%
print("\n" + "="*80)
print("PIPELINE COMPLETE")
print("="*80)
print("\nAll steps executed successfully!")
print("\nOutputs:")
print(f"  • Trained model: models/trained/xgboost_forecaster.pkl")
print(f"  • Forecasts: outputs/forecasts/")
print(f"  • Recommendations: outputs/recommendations/")
print(f"  • Visualizations: outputs/visualizations/")
print("\nNext steps:")
print("  1. Deploy model using FastAPI (src/api/fastapi_app.py)")
print("  2. Launch Streamlit UI for interactive analysis")
print("  3. Schedule batch prediction jobs")
print("  4. Set up monitoring and drift detection")
