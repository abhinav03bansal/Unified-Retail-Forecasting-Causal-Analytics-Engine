#!/usr/bin/env python3
"""
Retail Forecasting CLI Tool
Command-line interface for running forecasts and generating recommendations
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.ingestion.data_loader import DataLoader
from src.preprocessing.merger import DataMerger
from src.preprocessing.cleaner import DataCleaner
from src.features.time_features import TimeFeatureEngineer
from src.features.lag_features import LagFeatureEngineer
from src.features.retail_features import RetailFeatureEngineer
from src.forecasting.xgboost_forecaster import XGBoostForecaster
from src.causal.uplift_model import CausalAnalyzer
from src.prescriptive.optimizer import PrescriptiveOptimizer
from src.agent.insight_generator import InsightGenerator


def setup_logging(verbose: bool):
    """Configure logging"""
    level = "DEBUG" if verbose else "INFO"
    logger.remove()
    logger.add(sys.stderr, level=level, 
              format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>")


def load_and_prepare_data(store_id: int, sku_id: int, config_path: str) -> pd.DataFrame:
    """Load and prepare data for forecasting"""
    logger.info(f"Loading data for Store {store_id}, SKU {sku_id}")
    
    # Load data
    loader = DataLoader(config_path=config_path)
    datasets = loader.load_all_data(source='synthetic')
    
    # Clean
    cleaner = DataCleaner()
    cleaned_datasets = {}
    for name, df in datasets.items():
        cleaned_datasets[name] = cleaner.clean_pipeline(df)
    
    # Merge
    merger = DataMerger(config_path=config_path)
    df_unified = merger.create_unified_dataset(cleaned_datasets, save=False)
    
    # Filter for store-SKU
    df_subset = df_unified[
        (df_unified['store_id'] == store_id) & 
        (df_unified['sku_id'] == sku_id)
    ].copy()
    
    if len(df_subset) == 0:
        raise ValueError(f"No data found for Store {store_id}, SKU {sku_id}")
    
    logger.info(f"Loaded {len(df_subset)} records")
    return df_subset


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering"""
    logger.info("Engineering features...")
    
    time_eng = TimeFeatureEngineer()
    df = time_eng.create_all_time_features(df)
    
    lag_eng = LagFeatureEngineer()
    df = lag_eng.create_all_lag_features(df)
    
    retail_eng = RetailFeatureEngineer()
    df = retail_eng.create_all_retail_features(df)
    
    logger.info(f"Feature engineering complete. {len(df.columns)} features")
    return df


def train_and_forecast(df: pd.DataFrame, horizon: int, 
                       config_path: str) -> tuple:
    """Train model and generate forecast"""
    logger.info("Training XGBoost model...")
    
    forecaster = XGBoostForecaster(config_path=config_path)
    
    # Train-test split
    train_size = int(len(df) * 0.8)
    df_train = df.iloc[:train_size]
    df_test = df.iloc[train_size:]
    
    # Prepare features
    X_train, y_train = forecaster.prepare_features_target(df_train)
    X_test, y_test = forecaster.prepare_features_target(df_test)
    
    # Train
    metrics = forecaster.train(X_train, y_train, X_test, y_test)
    
    # Forecast
    logger.info(f"Generating {horizon}-day forecast...")
    forecast_df = forecaster.predict_multistep(df, horizon)
    
    return forecaster, forecast_df, metrics


def run_causal_analysis(df: pd.DataFrame) -> dict:
    """Perform causal inference analysis"""
    logger.info("Running causal analysis...")
    
    analyzer = CausalAnalyzer()
    
    # Promotion uplift
    uplift = analyzer.estimate_promotion_uplift(df)
    
    # Price elasticity
    elasticity = analyzer.estimate_price_elasticity(df)
    
    # Marketing ROI
    roi = analyzer.estimate_marketing_roi(df)
    
    return {
        'promotion_uplift': uplift,
        'price_elasticity': elasticity,
        'marketing_roi': roi
    }


def generate_recommendations(forecast_df: pd.DataFrame, 
                            current_state: dict,
                            causal_insights: dict,
                            config_path: str) -> dict:
    """Generate prescriptive recommendations"""
    logger.info("Generating recommendations...")
    
    optimizer = PrescriptiveOptimizer(config_path=config_path)
    
    recommendation = optimizer.generate_comprehensive_recommendation(
        forecast=forecast_df,
        current_state=current_state,
        causal_insights=causal_insights
    )
    
    return recommendation


def generate_insights(forecast_df: pd.DataFrame, 
                     metrics: dict,
                     df_historical: pd.DataFrame,
                     config_path: str) -> dict:
    """Generate GenAI insights"""
    logger.info("Generating AI insights...")
    
    insight_gen = InsightGenerator(config_path=config_path)
    
    forecast_data = {
        'horizon': len(forecast_df),
        'avg_prediction': forecast_df['prediction'].mean(),
        'trend': 'increasing' if forecast_df['prediction'].iloc[-1] > forecast_df['prediction'].iloc[0] else 'decreasing',
        'mape': metrics.get('validation', {}).get('mape', 0)
    }
    
    historical_data = {
        'avg_sales': df_historical['sales'].mean()
    }
    
    summary = insight_gen.generate_forecast_summary(forecast_data, historical_data)
    anomalies = insight_gen.detect_and_explain_anomalies(df_historical)
    
    return {
        'summary': summary,
        'anomalies': anomalies
    }


def save_outputs(store_id: int, sku_id: int, 
                forecast_df: pd.DataFrame,
                recommendation: dict,
                metrics: dict,
                insights: dict,
                output_dir: str):
    """Save all outputs"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"store{store_id}_sku{sku_id}_{timestamp}"
    
    # Save forecast
    forecast_path = output_path / f"{prefix}_forecast.csv"
    forecast_df.to_csv(forecast_path, index=False)
    logger.info(f"Forecast saved to {forecast_path}")
    
    # Save recommendation
    recommendation_path = output_path / f"{prefix}_recommendation.json"
    with open(recommendation_path, 'w') as f:
        json.dump(recommendation, f, indent=2)
    logger.info(f"Recommendation saved to {recommendation_path}")
    
    # Save metrics
    metrics_path = output_path / f"{prefix}_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Save insights
    insights_path = output_path / f"{prefix}_insights.json"
    with open(insights_path, 'w') as f:
        json.dump(insights, f, indent=2, default=str)
    logger.info(f"Insights saved to {insights_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Retail Forecasting & Analytics CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 30-day forecast for Store 1, SKU 101
  python run_forecast.py --store-id 1 --sku-id 101 --horizon 30
  
  # Full analysis with recommendations
  python run_forecast.py --store-id 1 --sku-id 101 --full-analysis
  
  # Custom output directory
  python run_forecast.py --store-id 1 --sku-id 101 --output-dir results/
        """
    )
    
    parser.add_argument('--store-id', type=int, required=True, 
                       help='Store ID')
    parser.add_argument('--sku-id', type=int, required=True,
                       help='SKU ID')
    parser.add_argument('--horizon', type=int, default=30,
                       help='Forecast horizon in days (default: 30)')
    parser.add_argument('--full-analysis', action='store_true',
                       help='Include causal analysis and recommendations')
    parser.add_argument('--config', default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--output-dir', default='outputs/cli_results',
                       help='Output directory for results')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    try:
        logger.info("="*60)
        logger.info("RETAIL FORECASTING CLI")
        logger.info("="*60)
        logger.info(f"Store: {args.store_id}, SKU: {args.sku_id}")
        logger.info(f"Horizon: {args.horizon} days")
        logger.info("="*60)
        
        # Load and prepare data
        df = load_and_prepare_data(args.store_id, args.sku_id, args.config)
        
        # Feature engineering
        df = engineer_features(df)
        
        # Train and forecast
        forecaster, forecast_df, metrics = train_and_forecast(df, args.horizon, args.config)
        
        logger.info("\n" + "="*60)
        logger.info("FORECAST METRICS")
        logger.info("="*60)
        logger.info(f"Train RMSE: {metrics['train']['rmse']:.2f}")
        logger.info(f"Train MAPE: {metrics['train']['mape']:.2f}%")
        logger.info(f"Val RMSE: {metrics['validation']['rmse']:.2f}")
        logger.info(f"Val MAPE: {metrics['validation']['mape']:.2f}%")
        
        # Full analysis
        causal_insights = None
        recommendation = None
        insights = None
        
        if args.full_analysis:
            # Causal analysis
            causal_results = run_causal_analysis(df)
            
            logger.info("\n" + "="*60)
            logger.info("CAUSAL INSIGHTS")
            logger.info("="*60)
            logger.info(f"Promotion Uplift: {causal_results['promotion_uplift'].get('ate_pct', 0):.1f}%")
            logger.info(f"Price Elasticity: {causal_results['price_elasticity'].get('elasticity', 0):.2f}")
            logger.info(f"Marketing ROI: {causal_results['marketing_roi'].get('roi_pct', 0):.1f}%")
            
            # Recommendations
            current_state = {
                'price': df['price'].iloc[-1],
                'cost': df['cost'].iloc[-1],
                'sales': df['sales'].iloc[-1],
                'margin': df['price'].iloc[-1] - df['cost'].iloc[-1],
                'inventory': 500,
                'days_since_promo': 30,
                'promo_cost': 800
            }
            
            causal_insights = {
                'price_elasticity': causal_results['price_elasticity'].get('elasticity', -1.2),
                'promotion_uplift': causal_results['promotion_uplift'].get('ate_pct', 15) / 100
            }
            
            recommendation = generate_recommendations(
                forecast_df, current_state, causal_insights, args.config
            )
            
            logger.info("\n" + "="*60)
            logger.info("RECOMMENDATIONS")
            logger.info("="*60)
            logger.info(f"Optimal Price: ${recommendation['pricing']['optimal_price']:.2f}")
            logger.info(f"Run Promotion: {recommendation['promotion']['should_run_promotion']}")
            logger.info(f"Order Inventory: {recommendation['inventory']['should_order']}")
            
            # Insights
            insights = generate_insights(forecast_df, metrics, df, args.config)
            
            logger.info("\n" + "="*60)
            logger.info("AI INSIGHTS")
            logger.info("="*60)
            logger.info(insights['summary'])
        
        # Save outputs
        save_outputs(
            args.store_id, args.sku_id,
            forecast_df, recommendation or {}, metrics, insights or {},
            args.output_dir
        )
        
        logger.info("\n" + "="*60)
        logger.info("COMPLETE")
        logger.info("="*60)
        logger.success(f"Results saved to {args.output_dir}")
        
        return 0
    
    except Exception as e:
        logger.error(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
