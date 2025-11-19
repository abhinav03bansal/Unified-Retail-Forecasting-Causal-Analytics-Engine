"""
Data Cleaning Module
Handles missing values, outliers, and data transformations
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger


class DataCleaner:
    """
    Cleans and preprocesses retail data
    """
    
    def __init__(self):
        self.imputation_strategies = {}
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "auto") -> pd.DataFrame:
        """
        Handle missing values using appropriate strategies
        
        Args:
            df: Input DataFrame
            strategy: Imputation strategy (auto, forward_fill, mean, median, drop)
        
        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        
        for col in df_clean.columns:
            missing_count = df_clean[col].isna().sum()
            
            if missing_count == 0:
                continue
            
            logger.info(f"Handling {missing_count} missing values in {col}")
            
            if strategy == "auto":
                # Automatic strategy selection based on data type
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    # Use forward fill for time series, median for others
                    if 'date' in df_clean.columns:
                        df_clean[col] = df_clean.groupby(['store_id', 'sku_id'])[col].fillna(method='ffill')
                        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                    else:
                        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                
                elif pd.api.types.is_categorical_dtype(df_clean[col]) or df_clean[col].dtype == 'object':
                    # Use mode for categorical
                    mode_value = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                    df_clean[col] = df_clean[col].fillna(mode_value)
            
            elif strategy == "forward_fill":
                df_clean[col] = df_clean[col].fillna(method='ffill')
            
            elif strategy == "mean":
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            
            elif strategy == "median":
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            
            elif strategy == "drop":
                df_clean = df_clean.dropna(subset=[col])
            
            self.imputation_strategies[col] = strategy
        
        logger.info(f"Missing value handling complete. Remaining missing: {df_clean.isna().sum().sum()}")
        return df_clean
    
    def remove_outliers(self, df: pd.DataFrame, columns: List[str], 
                       method: str = "iqr", threshold: float = 1.5) -> pd.DataFrame:
        """
        Remove outliers using IQR or z-score method
        
        Args:
            df: Input DataFrame
            columns: List of columns to check for outliers
            method: Detection method (iqr, zscore)
            threshold: Threshold multiplier
        
        Returns:
            DataFrame with outliers removed
        """
        df_clean = df.copy()
        initial_len = len(df_clean)
        
        for col in columns:
            if col not in df_clean.columns or not pd.api.types.is_numeric_dtype(df_clean[col]):
                continue
            
            if method == "iqr":
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outlier_mask = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                
            elif method == "zscore":
                z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
                outlier_mask = z_scores > threshold
            
            else:
                raise ValueError(f"Unknown outlier detection method: {method}")
            
            outlier_count = outlier_mask.sum()
            if outlier_count > 0:
                logger.info(f"Removing {outlier_count} outliers from {col}")
                df_clean = df_clean[~outlier_mask]
        
        removed = initial_len - len(df_clean)
        logger.info(f"Outlier removal complete. Removed {removed} records ({removed/initial_len*100:.2f}%)")
        
        return df_clean
    
    def cap_outliers(self, df: pd.DataFrame, columns: List[str], 
                    percentile_range: tuple = (0.01, 0.99)) -> pd.DataFrame:
        """
        Cap outliers at specified percentiles (winsorization)
        
        Args:
            df: Input DataFrame
            columns: Columns to cap
            percentile_range: Tuple of (lower, upper) percentiles
        
        Returns:
            DataFrame with capped values
        """
        df_capped = df.copy()
        
        for col in columns:
            if col not in df_capped.columns or not pd.api.types.is_numeric_dtype(df_capped[col]):
                continue
            
            lower = df_capped[col].quantile(percentile_range[0])
            upper = df_capped[col].quantile(percentile_range[1])
            
            capped_count = ((df_capped[col] < lower) | (df_capped[col] > upper)).sum()
            
            df_capped[col] = df_capped[col].clip(lower=lower, upper=upper)
            
            if capped_count > 0:
                logger.info(f"Capped {capped_count} values in {col} to [{lower:.2f}, {upper:.2f}]")
        
        return df_capped
    
    def normalize_columns(self, df: pd.DataFrame, columns: List[str], 
                         method: str = "standard") -> pd.DataFrame:
        """
        Normalize numeric columns
        
        Args:
            df: Input DataFrame
            columns: Columns to normalize
            method: Normalization method (standard, minmax, robust)
        
        Returns:
            DataFrame with normalized columns
        """
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
        
        df_norm = df.copy()
        
        scaler_map = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler()
        }
        
        if method not in scaler_map:
            raise ValueError(f"Unknown normalization method: {method}")
        
        scaler = scaler_map[method]
        
        for col in columns:
            if col in df_norm.columns and pd.api.types.is_numeric_dtype(df_norm[col]):
                df_norm[col] = scaler.fit_transform(df_norm[[col]])
                logger.info(f"Normalized {col} using {method} scaling")
        
        return df_norm
    
    def remove_duplicates(self, df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Remove duplicate records
        
        Args:
            df: Input DataFrame
            subset: Columns to check for duplicates
        
        Returns:
            DataFrame without duplicates
        """
        initial_len = len(df)
        df_dedup = df.drop_duplicates(subset=subset, keep='first')
        removed = initial_len - len(df_dedup)
        
        if removed > 0:
            logger.info(f"Removed {removed} duplicate records")
        
        return df_dedup
    
    def clean_pipeline(self, df: pd.DataFrame, 
                      remove_outliers: bool = False,
                      outlier_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Execute full cleaning pipeline
        
        Args:
            df: Input DataFrame
            remove_outliers: Whether to remove outliers
            outlier_columns: Columns to check for outliers
        
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning pipeline...")
        
        # Step 1: Remove duplicates
        df_clean = self.remove_duplicates(df)
        
        # Step 2: Handle missing values
        df_clean = self.handle_missing_values(df_clean, strategy="auto")
        
        # Step 3: Handle outliers (optional)
        if remove_outliers and outlier_columns:
            df_clean = self.cap_outliers(df_clean, outlier_columns)
        
        logger.info("Data cleaning pipeline complete")
        return df_clean


if __name__ == "__main__":
    from src.ingestion.data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    datasets = loader.load_all_data()
    
    # Clean sales data
    cleaner = DataCleaner()
    df_sales = cleaner.clean_pipeline(
        datasets['sales'],
        remove_outliers=True,
        outlier_columns=['sales', 'units_sold']
    )
    
    print(f"Original records: {len(datasets['sales'])}")
    print(f"Cleaned records: {len(df_sales)}")
    print(f"\nMissing values:\n{df_sales.isna().sum()}")
