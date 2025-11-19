"""
Time-based Feature Engineering
Creates temporal features for time series forecasting
"""

import pandas as pd
import numpy as np
from typing import List
from loguru import logger
import holidays


class TimeFeatureEngineer:
    """
    Generates time-based features for retail forecasting
    """
    
    def __init__(self, country: str = "US"):
        self.country = country
        self.holidays_calendar = holidays.country_holidays(country)
    
    def create_basic_time_features(self, df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Create basic temporal features
        
        Args:
            df: Input DataFrame
            date_col: Name of date column
        
        Returns:
            DataFrame with time features
        """
        df = df.copy()
        
        df['year'] = df[date_col].dt.year
        df['month'] = df[date_col].dt.month
        df['day'] = df[date_col].dt.day
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['day_of_year'] = df[date_col].dt.dayofyear
        df['week_of_year'] = df[date_col].dt.isocalendar().week
        df['quarter'] = df[date_col].dt.quarter
        
        # Boolean flags
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
        df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
        df['is_quarter_start'] = df[date_col].dt.is_quarter_start.astype(int)
        df['is_quarter_end'] = df[date_col].dt.is_quarter_end.astype(int)
        
        logger.info("Created basic time features")
        return df
    
    def create_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create cyclical encodings for temporal features
        
        Args:
            df: DataFrame with time features
        
        Returns:
            DataFrame with cyclical features
        """
        df = df.copy()
        
        # Day of week (0-6)
        if 'day_of_week' in df.columns:
            df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Month (1-12)
        if 'month' in df.columns:
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Day of year (1-365)
        if 'day_of_year' in df.columns:
            df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
            df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        
        logger.info("Created cyclical time features")
        return df
    
    def create_holiday_features(self, df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Create holiday-related features
        
        Args:
            df: Input DataFrame
            date_col: Date column name
        
        Returns:
            DataFrame with holiday features
        """
        df = df.copy()
        
        # Is holiday
        df['is_holiday'] = df[date_col].apply(lambda x: int(x in self.holidays_calendar))
        
        # Days to/from nearest holiday
        df['days_to_holiday'] = 0
        df['days_from_holiday'] = 0
        
        for idx, date in df[date_col].items():
            # Find nearest future holiday
            future_holidays = [h for h in self.holidays_calendar if h > date.date()]
            if future_holidays:
                nearest_future = min(future_holidays)
                df.loc[idx, 'days_to_holiday'] = (nearest_future - date.date()).days
            else:
                df.loc[idx, 'days_to_holiday'] = 365
            
            # Find nearest past holiday
            past_holidays = [h for h in self.holidays_calendar if h < date.date()]
            if past_holidays:
                nearest_past = max(past_holidays)
                df.loc[idx, 'days_from_holiday'] = (date.date() - nearest_past).days
            else:
                df.loc[idx, 'days_from_holiday'] = 365
        
        # Holiday proximity flags
        df['near_holiday'] = ((df['days_to_holiday'] <= 7) | (df['days_from_holiday'] <= 7)).astype(int)
        
        logger.info(f"Created holiday features. Found {df['is_holiday'].sum()} holidays")
        return df
    
    def create_special_events(self, df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Flag major retail events (Black Friday, Cyber Monday, etc.)
        
        Args:
            df: Input DataFrame
            date_col: Date column name
        
        Returns:
            DataFrame with event flags
        """
        df = df.copy()
        
        # Initialize event columns
        df['is_black_friday'] = 0
        df['is_cyber_monday'] = 0
        df['is_prime_day'] = 0
        df['is_back_to_school'] = 0
        
        for idx, date in df[date_col].items():
            # Black Friday (4th Thursday of November + 1 day)
            if date.month == 11:
                thursdays = [d for d in pd.date_range(f"{date.year}-11-01", f"{date.year}-11-30", freq='W-THU')]
                if len(thursdays) >= 4:
                    black_friday = thursdays[3] + pd.Timedelta(days=1)
                    if date.date() == black_friday.date():
                        df.loc[idx, 'is_black_friday'] = 1
            
            # Cyber Monday (Black Friday + 3 days)
            if date.month == 11:
                thursdays = [d for d in pd.date_range(f"{date.year}-11-01", f"{date.year}-11-30", freq='W-THU')]
                if len(thursdays) >= 4:
                    cyber_monday = thursdays[3] + pd.Timedelta(days=4)
                    if date.date() == cyber_monday.date():
                        df.loc[idx, 'is_cyber_monday'] = 1
            
            # Prime Day (mid-July, approximate)
            if date.month == 7 and 10 <= date.day <= 16:
                df.loc[idx, 'is_prime_day'] = 1
            
            # Back to School (August)
            if date.month == 8:
                df.loc[idx, 'is_back_to_school'] = 1
        
        logger.info("Created special event features")
        return df
    
    def create_time_since_features(self, df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Create 'time since' features
        
        Args:
            df: Input DataFrame
            date_col: Date column name
        
        Returns:
            DataFrame with time-since features
        """
        df = df.copy()
        
        # Days since start
        min_date = df[date_col].min()
        df['days_since_start'] = (df[date_col] - min_date).dt.days
        
        logger.info("Created time-since features")
        return df
    
    def create_all_time_features(self, df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Create all time-based features
        
        Args:
            df: Input DataFrame
            date_col: Date column name
        
        Returns:
            DataFrame with all time features
        """
        logger.info("Creating comprehensive time features...")
        
        df = self.create_basic_time_features(df, date_col)
        df = self.create_cyclical_features(df)
        df = self.create_holiday_features(df, date_col)
        df = self.create_special_events(df, date_col)
        df = self.create_time_since_features(df, date_col)
        
        logger.info("All time features created successfully")
        return df


if __name__ == "__main__":
    # Example usage
    from src.preprocessing.merger import DataMerger
    from src.ingestion.data_loader import DataLoader
    
    loader = DataLoader()
    datasets = loader.load_all_data()
    
    merger = DataMerger()
    df_unified = merger.create_unified_dataset(datasets, save=False)
    
    # Create time features
    time_engineer = TimeFeatureEngineer(country="US")
    df_with_time = time_engineer.create_all_time_features(df_unified)
    
    print(f"\nTime features created:")
    time_cols = [c for c in df_with_time.columns if c not in df_unified.columns]
    print(time_cols)
    print(f"\nTotal features: {len(df_with_time.columns)}")
