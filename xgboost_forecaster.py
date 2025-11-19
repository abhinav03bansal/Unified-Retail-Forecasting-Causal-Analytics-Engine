"""
XGBoost Time Series Forecasting Module
Multi-step ahead forecasting with cross-validation
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import joblib
from pathlib import Path
import yaml
from loguru import logger
import matplotlib.pyplot as plt


class XGBoostForecaster:
    """
    XGBoost-based time series forecaster with multi-step prediction
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.xgb_params = self.config['forecasting']['xgboost']
        self.horizon = self.config['forecasting']['horizon']
        
        self.model = None
        self.feature_importance = None
        self.feature_names = None
    
    def prepare_features_target(self, df: pd.DataFrame, target_col: str = 'sales',
                               exclude_cols: List[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for modeling
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            exclude_cols: Columns to exclude from features
        
        Returns:
            Tuple of (X, y)
        """
        if exclude_cols is None:
            exclude_cols = ['date', 'store_id', 'sku_id', target_col, 'created_at']
        
        # Remove non-feature columns
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # Handle categorical columns
        X = df[feature_cols].copy()
        
        # Convert categorical to numeric
        for col in X.select_dtypes(include=['object', 'category']).columns:
            X[col] = pd.Categorical(X[col]).codes
        
        y = df[target_col].copy()
        
        # Remove rows with NaN in features or target
        valid_mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[valid_mask]
        y = y[valid_mask]
        
        self.feature_names = X.columns.tolist()
        
        logger.info(f"Prepared features: {X.shape[1]} features, {len(X)} samples")
        return X, y
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
             X_val: Optional[pd.DataFrame] = None, 
             y_val: Optional[pd.Series] = None) -> Dict:
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
        
        Returns:
            Training metrics dictionary
        """
        logger.info("Training XGBoost model...")
        
        # Prepare DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train)
        
        eval_list = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            eval_list.append((dval, 'validation'))
        
        # Train model
        self.model = xgb.train(
            params=self.xgb_params,
            dtrain=dtrain,
            num_boost_round=self.xgb_params.get('n_estimators', 500),
            evals=eval_list,
            early_stopping_rounds=self.xgb_params.get('early_stopping_rounds', 50),
            verbose_eval=False
        )
        
        # Get feature importance
        self.feature_importance = self.model.get_score(importance_type='gain')
        
        # Calculate metrics
        y_train_pred = self.predict(X_train)
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        
        metrics = {'train': train_metrics}
        
        if X_val is not None and y_val is not None:
            y_val_pred = self.predict(X_val)
            val_metrics = self.calculate_metrics(y_val, y_val_pred)
            metrics['validation'] = val_metrics
        
        logger.info(f"Training complete. Train RMSE: {train_metrics['rmse']:.2f}")
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features DataFrame
        
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        dtest = xgb.DMatrix(X)
        predictions = self.model.predict(dtest)
        
        return predictions
    
    def predict_multistep(self, df_initial: pd.DataFrame, n_steps: int,
                         feature_engineer_func=None) -> pd.DataFrame:
        """
        Multi-step ahead forecasting
        
        Args:
            df_initial: Initial DataFrame with features
            n_steps: Number of steps to forecast
            feature_engineer_func: Function to regenerate features
        
        Returns:
            DataFrame with predictions
        """
        predictions = []
        df_current = df_initial.copy()
        
        for step in range(n_steps):
            # Prepare features
            X, _ = self.prepare_features_target(df_current.tail(1), target_col='sales')
            
            # Predict
            pred = self.predict(X)[0]
            predictions.append(pred)
            
            # Update for next step (simplified - in production, properly update all features)
            next_row = df_current.iloc[-1:].copy()
            next_row['sales'] = pred
            
            if 'date' in next_row.columns:
                next_row['date'] = next_row['date'] + pd.Timedelta(days=1)
            
            df_current = pd.concat([df_current, next_row], ignore_index=True)
        
        forecast_df = pd.DataFrame({
            'step': range(1, n_steps + 1),
            'prediction': predictions
        })
        
        logger.info(f"Generated {n_steps}-step forecast")
        return forecast_df
    
    def calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict:
        """
        Calculate forecasting metrics
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # SMAPE
        smape = np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'r2': float(r2),
            'mape': float(mape),
            'smape': float(smape)
        }
    
    def sliding_window_cv(self, df: pd.DataFrame, n_splits: int = 5,
                         test_size: int = 30) -> List[Dict]:
        """
        Sliding window cross-validation
        
        Args:
            df: Input DataFrame
            n_splits: Number of CV splits
            test_size: Size of test set
        
        Returns:
            List of metrics for each fold
        """
        logger.info(f"Performing {n_splits}-fold sliding window cross-validation...")
        
        cv_results = []
        
        X, y = self.prepare_features_target(df)
        
        total_size = len(X)
        step_size = (total_size - test_size) // n_splits
        
        for fold in range(n_splits):
            train_end = (fold + 1) * step_size
            test_start = train_end
            test_end = test_start + test_size
            
            if test_end > total_size:
                break
            
            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[test_start:test_end]
            y_test = y.iloc[test_start:test_end]
            
            # Train on fold
            self.train(X_train, y_train)
            
            # Evaluate
            y_pred = self.predict(X_test)
            metrics = self.calculate_metrics(y_test, y_pred)
            metrics['fold'] = fold + 1
            
            cv_results.append(metrics)
            
            logger.info(f"Fold {fold + 1}: RMSE={metrics['rmse']:.2f}, MAPE={metrics['mape']:.2f}%")
        
        # Average metrics
        avg_metrics = {}
        for key in ['rmse', 'mae', 'mape', 'smape', 'r2']:
            avg_metrics[f'avg_{key}'] = np.mean([r[key] for r in cv_results])
            avg_metrics[f'std_{key}'] = np.std([r[key] for r in cv_results])
        
        logger.info(f"CV Average RMSE: {avg_metrics['avg_rmse']:.2f} (+/- {avg_metrics['std_rmse']:.2f})")
        
        return cv_results, avg_metrics
    
    def plot_feature_importance(self, top_n: int = 20, save_path: Optional[str] = None):
        """
        Plot feature importance
        
        Args:
            top_n: Number of top features to show
            save_path: Path to save plot
        """
        if self.feature_importance is None:
            logger.warning("No feature importance available")
            return
        
        # Sort by importance
        importance_df = pd.DataFrame([
            {'feature': k, 'importance': v}
            for k, v in self.feature_importance.items()
        ]).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(importance_df)), importance_df['importance'])
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Importance (Gain)')
        plt.title(f'Top {top_n} Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.close()
    
    def save_model(self, path: str):
        """Save trained model"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'config': self.config
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model"""
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        
        logger.info(f"Model loaded from {path}")


def main():
    """Main training pipeline"""
    from src.ingestion.data_loader import DataLoader
    from src.preprocessing.merger import DataMerger
    from src.features.time_features import TimeFeatureEngineer
    from src.features.lag_features import LagFeatureEngineer
    from src.features.retail_features import RetailFeatureEngineer
    
    # Load and prepare data
    loader = DataLoader()
    datasets = loader.load_all_data()
    
    merger = DataMerger()
    df_unified = merger.create_unified_dataset(datasets, save=False)
    
    # Feature engineering
    time_eng = TimeFeatureEngineer()
    df = time_eng.create_all_time_features(df_unified)
    
    lag_eng = LagFeatureEngineer()
    df = lag_eng.create_all_lag_features(df)
    
    retail_eng = RetailFeatureEngineer()
    df = retail_eng.create_all_retail_features(df)
    
    # Filter one store-SKU for demo
    df_subset = df[(df['store_id'] == 1) & (df['sku_id'] == 101)].copy()
    
    # Train-test split
    train_size = int(len(df_subset) * 0.8)
    df_train = df_subset.iloc[:train_size]
    df_test = df_subset.iloc[train_size:]
    
    # Train model
    forecaster = XGBoostForecaster()
    
    X_train, y_train = forecaster.prepare_features_target(df_train)
    X_test, y_test = forecaster.prepare_features_target(df_test)
    
    metrics = forecaster.train(X_train, y_train, X_test, y_test)
    
    print("\n=== Training Results ===")
    print(f"Train RMSE: {metrics['train']['rmse']:.2f}")
    print(f"Train MAPE: {metrics['train']['mape']:.2f}%")
    print(f"Val RMSE: {metrics['validation']['rmse']:.2f}")
    print(f"Val MAPE: {metrics['validation']['mape']:.2f}%")
    
    # Save model
    forecaster.save_model("models/trained/xgboost_forecaster.pkl")
    
    # Plot feature importance
    Path("outputs/visualizations").mkdir(parents=True, exist_ok=True)
    forecaster.plot_feature_importance(
        save_path="outputs/visualizations/feature_importance.png"
    )


if __name__ == "__main__":
    main()
