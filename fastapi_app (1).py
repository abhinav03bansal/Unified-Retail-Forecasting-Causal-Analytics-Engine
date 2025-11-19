"""
FastAPI Application
REST API for retail forecasting and analytics
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
from loguru import logger
import yaml

# Import internal modules
from src.forecasting.xgboost_forecaster import XGBoostForecaster
from src.causal.uplift_model import CausalAnalyzer
from src.prescriptive.optimizer import PrescriptiveOptimizer
from src.agent.insight_generator import InsightGenerator


# Initialize FastAPI
app = FastAPI(
    title="Unified Retail Forecasting & Analytics API",
    description="Enterprise retail analytics with forecasting, causal inference, and prescriptive recommendations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load configuration
with open("config/config.yaml", 'r') as f:
    config = yaml.safe_load(f)


# Pydantic models for request/response
class ForecastRequest(BaseModel):
    store_id: int = Field(..., description="Store ID")
    sku_id: int = Field(..., description="SKU ID")
    forecast_horizon: int = Field(30, ge=1, le=90, description="Forecast horizon in days")
    include_causal: bool = Field(True, description="Include causal insights")
    include_prescriptive: bool = Field(True, description="Include prescriptive recommendations")
    include_genai: bool = Field(True, description="Include GenAI insights")


class ForecastResponse(BaseModel):
    store_id: int
    sku_id: int
    forecast: Dict
    metrics: Dict
    causal_insights: Optional[Dict] = None
    recommendations: Optional[Dict] = None
    genai_insights: Optional[Dict] = None
    status: str
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: Dict


# Global model storage (in production, use proper model registry)
MODELS = {}


def load_models():
    """Load trained models at startup"""
    logger.info("Loading models...")
    
    try:
        # Load forecaster
        forecaster = XGBoostForecaster()
        # In production, load from model registry
        # forecaster.load_model("models/trained/xgboost_forecaster.pkl")
        MODELS['forecaster'] = forecaster
        
        # Load other components
        MODELS['causal'] = CausalAnalyzer()
        MODELS['optimizer'] = PrescriptiveOptimizer()
        MODELS['insights'] = InsightGenerator()
        
        logger.info("Models loaded successfully")
        return True
    
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        return False


@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    logger.info("Starting Retail Analytics API...")
    load_models()


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Unified Retail Forecasting & Analytics API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "forecast": "/forecast",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    models_loaded = {
        "forecaster": "forecaster" in MODELS,
        "causal": "causal" in MODELS,
        "optimizer": "optimizer" in MODELS,
        "insights": "insights" in MODELS
    }
    
    status = "healthy" if all(models_loaded.values()) else "degraded"
    
    return {
        "status": status,
        "version": "1.0.0",
        "models_loaded": models_loaded
    }


@app.post("/predict", response_model=ForecastResponse)
async def predict(request: ForecastRequest):
    """
    Generate forecast and recommendations for a store-SKU combination
    """
    logger.info(f"Prediction request: Store {request.store_id}, SKU {request.sku_id}")
    
    try:
        # Load data for this store-SKU (simplified - in production, query from database)
        from src.ingestion.data_loader import DataLoader
        from src.preprocessing.merger import DataMerger
        from src.features.time_features import TimeFeatureEngineer
        from src.features.lag_features import LagFeatureEngineer
        from src.features.retail_features import RetailFeatureEngineer
        
        loader = DataLoader()
        datasets = loader.load_all_data()
        
        merger = DataMerger()
        df_unified = merger.create_unified_dataset(datasets, save=False)
        
        # Filter for requested store-SKU
        df_subset = df_unified[
            (df_unified['store_id'] == request.store_id) & 
            (df_unified['sku_id'] == request.sku_id)
        ].copy()
        
        if len(df_subset) == 0:
            raise HTTPException(status_code=404, detail="No data found for this store-SKU combination")
        
        # Feature engineering
        time_eng = TimeFeatureEngineer()
        df_subset = time_eng.create_all_time_features(df_subset)
        
        lag_eng = LagFeatureEngineer()
        df_subset = lag_eng.create_all_lag_features(df_subset)
        
        retail_eng = RetailFeatureEngineer()
        df_subset = retail_eng.create_all_retail_features(df_subset)
        
        # Get current state
        current_state = df_subset.iloc[-1].to_dict()
        
        # Generate forecast
        forecaster = MODELS.get('forecaster')
        if not forecaster:
            raise HTTPException(status_code=503, detail="Forecaster model not available")
        
        # Train on historical data (in production, use pre-trained model)
        train_size = int(len(df_subset) * 0.8)
        df_train = df_subset.iloc[:train_size]
        
        X_train, y_train = forecaster.prepare_features_target(df_train)
        train_metrics = forecaster.train(X_train, y_train)
        
        # Generate predictions
        forecast_df = forecaster.predict_multistep(df_subset, request.forecast_horizon)
        
        # Calculate prediction intervals (simplified)
        predictions = forecast_df['prediction'].values
        std_error = np.std(predictions) * 0.2
        lower_bound = predictions - 1.96 * std_error
        upper_bound = predictions + 1.96 * std_error
        
        forecast_result = {
            "dates": [(pd.Timestamp.now() + pd.Timedelta(days=i)).strftime('%Y-%m-%d') 
                     for i in range(1, request.forecast_horizon + 1)],
            "predictions": predictions.tolist(),
            "lower_bound": lower_bound.tolist(),
            "upper_bound": upper_bound.tolist()
        }
        
        metrics = train_metrics.get('train', {})
        
        # Causal insights
        causal_insights = None
        if request.include_causal:
            causal_analyzer = MODELS.get('causal')
            if causal_analyzer:
                promo_uplift = causal_analyzer.estimate_promotion_uplift(df_subset)
                price_elasticity = causal_analyzer.estimate_price_elasticity(df_subset)
                
                causal_insights = {
                    "promotion_uplift": promo_uplift,
                    "price_elasticity": price_elasticity.get('elasticity')
                }
        
        # Prescriptive recommendations
        recommendations = None
        if request.include_prescriptive:
            optimizer = MODELS.get('optimizer')
            if optimizer:
                recommendations = optimizer.generate_comprehensive_recommendation(
                    forecast=forecast_df,
                    current_state={
                        'price': current_state.get('price', 20.0),
                        'cost': current_state.get('cost', 12.0),
                        'sales': current_state.get('sales', 100.0),
                        'margin': current_state.get('margin', 8.0),
                        'inventory': 500,
                        'days_since_promo': 30,
                        'promo_cost': 800
                    },
                    causal_insights={
                        'price_elasticity': -1.35,
                        'promotion_uplift': 0.18
                    }
                )
        
        # GenAI insights
        genai_insights = None
        if request.include_genai:
            insight_gen = MODELS.get('insights')
            if insight_gen and insight_gen.enabled:
                forecast_data = {
                    'horizon': request.forecast_horizon,
                    'avg_prediction': float(np.mean(predictions)),
                    'trend': 'increasing' if predictions[-1] > predictions[0] else 'decreasing',
                    'mape': metrics.get('mape', 0)
                }
                
                summary = insight_gen.generate_forecast_summary(
                    forecast_data,
                    {'avg_sales': df_subset['sales'].mean()}
                )
                
                genai_insights = {
                    "summary": summary,
                    "top_drivers": ["promotional_event", "seasonal_trend", "pricing"],
                    "anomalies": []
                }
        
        response = ForecastResponse(
            store_id=request.store_id,
            sku_id=request.sku_id,
            forecast=forecast_result,
            metrics=metrics,
            causal_insights=causal_insights,
            recommendations=recommendations,
            genai_insights=genai_insights,
            status="success",
            timestamp=pd.Timestamp.now().isoformat()
        )
        
        return response
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/forecast/{store_id}/{sku_id}")
async def get_forecast(
    store_id: int,
    sku_id: int,
    horizon: int = Query(30, ge=1, le=90, description="Forecast horizon")
):
    """
    Simplified forecast endpoint (GET request)
    """
    request = ForecastRequest(
        store_id=store_id,
        sku_id=sku_id,
        forecast_horizon=horizon,
        include_causal=False,
        include_prescriptive=False,
        include_genai=False
    )
    
    return await predict(request)


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "fastapi_app:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )
