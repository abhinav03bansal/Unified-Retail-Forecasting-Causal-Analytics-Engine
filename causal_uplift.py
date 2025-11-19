"""
Causal Inference and Uplift Modeling
Estimates treatment effects for promotions and pricing
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from loguru import logger

try:
    from econml.dml import CausalForestDML
    from econml.dr import DRLearner
    ECONML_AVAILABLE = True
except ImportError:
    ECONML_AVAILABLE = False
    logger.warning("EconML not available. Using simplified causal estimation.")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


class CausalAnalyzer:
    """
    Causal inference for retail interventions
    """
    
    def __init__(self):
        self.ate_results = {}
        self.elasticity_results = {}
    
    def estimate_promotion_uplift(self, df: pd.DataFrame, 
                                  treatment_col: str = 'promotion_active',
                                  outcome_col: str = 'sales',
                                  confounders: List[str] = None) -> Dict:
        """
        Estimate promotion uplift using causal inference
        
        Args:
            df: Input DataFrame
            treatment_col: Binary treatment indicator
            outcome_col: Outcome variable (sales)
            confounders: List of confounding variables
        
        Returns:
            Dictionary with ATE and heterogeneous effects
        """
        logger.info("Estimating promotion uplift...")
        
        if confounders is None:
            confounders = ['price', 'day_of_week', 'is_holiday']
        
        # Filter valid confounders
        confounders = [c for c in confounders if c in df.columns]
        
        if not confounders:
            logger.warning("No valid confounders found. Using simplified estimation.")
            return self._simple_uplift(df, treatment_col, outcome_col)
        
        # Prepare data
        X = df[confounders].copy()
        T = df[treatment_col].values
        Y = df[outcome_col].values
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Convert categorical
        for col in X.select_dtypes(include=['object', 'category']).columns:
            X[col] = pd.Categorical(X[col]).codes
        
        if ECONML_AVAILABLE:
            try:
                # Use Causal Forest for heterogeneous treatment effects
                model = CausalForestDML(
                    model_y=RandomForestRegressor(n_estimators=100, random_state=42),
                    model_t=RandomForestRegressor(n_estimators=100, random_state=42),
                    n_estimators=100,
                    random_state=42
                )
                
                model.fit(Y, T, X=X)
                
                # Average Treatment Effect
                ate = model.ate(X)
                
                # Conditional Average Treatment Effect
                cate = model.effect(X)
                
                results = {
                    'ate': float(ate),
                    'ate_pct': float(ate / Y.mean() * 100),
                    'cate_mean': float(cate.mean()),
                    'cate_std': float(cate.std()),
                    'method': 'causal_forest'
                }
                
                logger.info(f"Promotion ATE: {ate:.2f} ({results['ate_pct']:.1f}%)")
                return results
            
            except Exception as e:
                logger.warning(f"EconML failed: {e}. Using fallback method.")
                return self._simple_uplift(df, treatment_col, outcome_col)
        
        else:
            return self._simple_uplift(df, treatment_col, outcome_col)
    
    def _simple_uplift(self, df: pd.DataFrame, treatment_col: str, 
                      outcome_col: str) -> Dict:
        """
        Simple difference-in-means uplift estimation
        
        Args:
            df: Input DataFrame
            treatment_col: Treatment indicator
            outcome_col: Outcome variable
        
        Returns:
            Uplift dictionary
        """
        treated = df[df[treatment_col] == 1][outcome_col]
        control = df[df[treatment_col] == 0][outcome_col]
        
        ate = treated.mean() - control.mean()
        ate_pct = (ate / control.mean() * 100) if control.mean() > 0 else 0
        
        # Statistical test
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(treated, control)
        
        results = {
            'ate': float(ate),
            'ate_pct': float(ate_pct),
            'treated_mean': float(treated.mean()),
            'control_mean': float(control.mean()),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'method': 'simple_diff'
        }
        
        logger.info(f"Simple ATE: {ate:.2f} ({ate_pct:.1f}%), p={p_value:.4f}")
        return results
    
    def estimate_price_elasticity(self, df: pd.DataFrame,
                                  price_col: str = 'price',
                                  sales_col: str = 'sales',
                                  method: str = 'log_log') -> Dict:
        """
        Estimate price elasticity of demand
        
        Args:
            df: Input DataFrame
            price_col: Price column
            sales_col: Sales column
            method: Estimation method (log_log, linear)
        
        Returns:
            Elasticity results
        """
        logger.info("Estimating price elasticity...")
        
        # Remove zero/negative values
        df_clean = df[(df[price_col] > 0) & (df[sales_col] > 0)].copy()
        
        if len(df_clean) == 0:
            logger.warning("No valid data for elasticity estimation")
            return {'elasticity': None, 'method': method}
        
        if method == 'log_log':
            # Log-log model: log(Q) = a + b*log(P)
            # Elasticity = b
            df_clean['log_price'] = np.log(df_clean[price_col])
            df_clean['log_sales'] = np.log(df_clean[sales_col])
            
            X = df_clean[['log_price']].values
            y = df_clean['log_sales'].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            elasticity = model.coef_[0]
            r2 = model.score(X, y)
            
        elif method == 'linear':
            # Linear model: Q = a + b*P
            # Elasticity = (b * P) / Q at mean values
            X = df_clean[[price_col]].values
            y = df_clean[sales_col].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            mean_price = df_clean[price_col].mean()
            mean_sales = df_clean[sales_col].mean()
            
            elasticity = (model.coef_[0] * mean_price) / mean_sales
            r2 = model.score(X, y)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        results = {
            'elasticity': float(elasticity),
            'r2': float(r2),
            'method': method,
            'interpretation': 'elastic' if abs(elasticity) > 1 else 'inelastic'
        }
        
        logger.info(f"Price elasticity: {elasticity:.2f} ({results['interpretation']})")
        return results
    
    def estimate_marketing_roi(self, df: pd.DataFrame,
                              spend_col: str = 'marketing_spend',
                              sales_col: str = 'sales',
                              lag_days: int = 7) -> Dict:
        """
        Estimate marketing ROI with lag effects
        
        Args:
            df: Input DataFrame
            spend_col: Marketing spend column
            sales_col: Sales column
            lag_days: Days to lag marketing spend
        
        Returns:
            ROI estimation
        """
        logger.info(f"Estimating marketing ROI with {lag_days}-day lag...")
        
        df_clean = df.copy()
        
        # Create lagged marketing spend
        df_clean['marketing_lag'] = df_clean[spend_col].shift(lag_days)
        
        # Remove NaN
        df_clean = df_clean.dropna(subset=['marketing_lag', sales_col])
        
        if len(df_clean) == 0:
            return {'roi': None, 'lift_per_dollar': None}
        
        # Regression: sales ~ marketing_lag
        X = df_clean[['marketing_lag']].values
        y = df_clean[sales_col].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        lift_per_dollar = model.coef_[0]
        
        # Calculate ROI (assuming margin)
        # Simplified: assume 30% margin
        margin_rate = 0.30
        roi = (lift_per_dollar * margin_rate - 1) * 100
        
        results = {
            'lift_per_dollar': float(lift_per_dollar),
            'roi_pct': float(roi),
            'lag_days': lag_days,
            'r2': float(model.score(X, y))
        }
        
        logger.info(f"Marketing ROI: {roi:.1f}%, Lift per $: {lift_per_dollar:.2f}")
        return results
    
    def simulate_counterfactual(self, df: pd.DataFrame, 
                               intervention: Dict,
                               outcome_col: str = 'sales') -> pd.DataFrame:
        """
        Simulate counterfactual scenarios
        
        Args:
            df: Input DataFrame
            intervention: Dictionary of interventions (e.g., {'price': -5})
            outcome_col: Outcome to predict
        
        Returns:
            DataFrame with counterfactual predictions
        """
        logger.info(f"Simulating counterfactual: {intervention}")
        
        df_counterfactual = df.copy()
        
        # Apply interventions
        for col, change in intervention.items():
            if col in df_counterfactual.columns:
                if isinstance(change, (int, float)):
                    df_counterfactual[col] = df_counterfactual[col] + change
                else:
                    df_counterfactual[col] = change
        
        # For demo, use simple rule-based prediction
        # In production, use trained model
        
        if 'price' in intervention:
            # Assume elasticity of -1.2
            price_change_pct = intervention['price'] / df['price'].mean()
            sales_change_pct = -1.2 * price_change_pct
            
            df_counterfactual['counterfactual_sales'] = \
                df[outcome_col] * (1 + sales_change_pct)
        
        return df_counterfactual


if __name__ == "__main__":
    from src.ingestion.data_loader import DataLoader
    from src.preprocessing.merger import DataMerger
    
    # Load data
    loader = DataLoader()
    datasets = loader.load_all_data()
    
    merger = DataMerger()
    df = merger.create_unified_dataset(datasets, save=False)
    
    # Filter one store-SKU
    df_subset = df[(df['store_id'] == 1) & (df['sku_id'] == 101)].copy()
    
    # Causal analysis
    analyzer = CausalAnalyzer()
    
    # Promotion uplift
    uplift = analyzer.estimate_promotion_uplift(df_subset)
    print("\n=== Promotion Uplift ===")
    print(uplift)
    
    # Price elasticity
    elasticity = analyzer.estimate_price_elasticity(df_subset)
    print("\n=== Price Elasticity ===")
    print(elasticity)
    
    # Marketing ROI
    roi = analyzer.estimate_marketing_roi(df_subset)
    print("\n=== Marketing ROI ===")
    print(roi)
