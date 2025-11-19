"""
Lag and Rolling Features
Creates lagged values and rolling aggregations for time series
"""

import pandas as pd
import numpy as np
from typing import List
from loguru import logger
import yaml


class LagFeatureEngineer:
    """
    Generates lag and rolling window features
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.lag_periods = self.config['features']['lag_periods']
        self.rolling_windows = self.config['features']['rolling_windows']
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str, 
                           group_cols: List[str] = None, 
                           lag_periods: List[int] = None) -> pd.DataFrame:
        """
        Create lagged features
        
        Args:
            df: Input DataFrame
            target_col: Column to lag
            group_cols: Columns to group by (e.g., store_id, sku_id)
            lag_periods: List of lag periods
        
        Returns:
            DataFrame with lag features
        """
        df = df.copy()
        
        if lag_periods is None:
            lag_periods = self.lag_periods
        
        if group_cols:
            for lag in lag_periods:
                df[f'{target_col}_lag_{lag}'] = df.groupby(group_cols)[target_col].shift(lag)
        else:
            for lag in lag_periods:
                df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        logger.info(f"Created {len(lag_periods)} lag features for {target_col}")
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, target_col: str,
                               group_cols: List[str] = None,
                               windows: List[int] = None) -> pd.DataFrame:
        """
        Create rolling window aggregations
        
        Args:
            df: Input DataFrame
            target_col: Column to aggregate
            group_cols: Columns to group by
            windows: List of window sizes
        
        Returns:
            DataFrame with rolling features
        """
        df = df.copy()
        
        if windows is None:
            windows = self.rolling_windows
        
        for window in windows:
            if group_cols:
                # Rolling mean
                df[f'{target_col}_rolling_mean_{window}'] = \
                    df.groupby(group_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).mean()
                    )
                
                # Rolling std
                df[f'{target_col}_rolling_std_{window}'] = \
                    df.groupby(group_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).std()
                    )
                
                # Rolling min/max
                df[f'{target_col}_rolling_min_{window}'] = \
                    df.groupby(group_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).min()
                    )
                
                df[f'{target_col}_rolling_max_{window}'] = \
                    df.groupby(group_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).max()
                    )
            else:
                df[f'{target_col}_rolling_mean_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).mean()
                
                df[f'{target_col}_rolling_std_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).std()
                
                df[f'{target_col}_rolling_min_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).min()
                
                df[f'{target_col}_rolling_max_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).max()
        
        logger.info(f"Created rolling features for {target_col} with windows {windows}")
        return df
    
    def create_exponential_moving_average(self, df: pd.DataFrame, target_col: str,
                                         spans: List[int] = [7, 14, 30],
                                         group_cols: List[str] = None) -> pd.DataFrame:
        """
        Create exponential moving averages
        
        Args:
            df: Input DataFrame
            target_col: Column to smooth
            spans: List of EMA spans
            group_cols: Columns to group by
        
        Returns:
            DataFrame with EMA features
        """
        df = df.copy()
        
        for span in spans:
            if group_cols:
                df[f'{target_col}_ema_{span}'] = \
                    df.groupby(group_cols)[target_col].transform(
                        lambda x: x.ewm(span=span, adjust=False).mean()
                    )
            else:
                df[f'{target_col}_ema_{span}'] = \
                    df[target_col].ewm(span=span, adjust=False).mean()
        
        logger.info(f"Created EMA features for {target_col}")
        return df
    
    def create_diff_features(self, df: pd.DataFrame, target_col: str,
                            periods: List[int] = [1, 7],
                            group_cols: List[str] = None) -> pd.DataFrame:
        """
        Create differenced features
        
        Args:
            df: Input DataFrame
            target_col: Column to difference
            periods: Periods to difference
            group_cols: Columns to group by
        
        Returns:
            DataFrame with diff features
        """
        df = df.copy()
        
        for period in periods:
            if group_cols:
                df[f'{target_col}_diff_{period}'] = \
                    df.groupby(group_cols)[target_col].diff(period)
            else:
                df[f'{target_col}_diff_{period}'] = df[target_col].diff(period)
        
        logger.info(f"Created diff features for {target_col}")
        return df
    
    def create_all_lag_features(self, df: pd.DataFrame, target_col: str = 'sales',
                               group_cols: List[str] = ['store_id', 'sku_id']) -> pd.DataFrame:
        """
        Create all lag-based features
        
        Args:
            df: Input DataFrame
            target_col: Target column
            group_cols: Grouping columns
        
        Returns:
            DataFrame with all lag features
        """
        logger.info(f"Creating comprehensive lag features for {target_col}...")
        
        df = self.create_lag_features(df, target_col, group_cols)
        df = self.create_rolling_features(df, target_col, group_cols)
        df = self.create_exponential_moving_average(df, target_col, group_cols=group_cols)
        df = self.create_diff_features(df, target_col, group_cols=group_cols)
        
        logger.info("All lag features created successfully")
        return df


if __name__ == "__main__":
    from src.preprocessing.merger import DataMerger
    from src.ingestion.data_loader import DataLoader
    
    loader = DataLoader()
    datasets = loader.load_all_data()
    
    merger = DataMerger()
    df_unified = merger.create_unified_dataset(datasets, save=False)
    
    # Create lag features
    lag_engineer = LagFeatureEngineer()
    df_with_lags = lag_engineer.create_all_lag_features(df_unified, target_col='sales')
    
    lag_cols = [c for c in df_with_lags.columns if 'lag' in c or 'rolling' in c or 'ema' in c or 'diff' in c]
    print(f"\nLag features created: {len(lag_cols)}")
    print(lag_cols[:10])
