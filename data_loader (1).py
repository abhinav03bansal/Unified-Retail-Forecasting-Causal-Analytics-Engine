"""
Data Ingestion Module
Loads sales, pricing, promotions, competitor, and external data
Generates synthetic datasets for demo purposes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import yaml
from loguru import logger


class DataLoader:
    """
    Unified data loader for retail analytics engine
    Supports multiple data sources and synthetic data generation
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = Path(self.config['data']['raw_path'])
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DataLoader initialized with config: {config_path}")
    
    def generate_synthetic_data(self) -> Dict[str, pd.DataFrame]:
        """
        Generate comprehensive synthetic retail dataset
        
        Returns:
            Dictionary containing all dataframes:
            - sales
            - pricing
            - promotions
            - competitor
            - marketing
            - macro
        """
        logger.info("Generating synthetic retail data...")
        
        cfg = self.config['synthetic']
        n_stores = cfg['n_stores']
        n_skus = cfg['n_skus']
        start = pd.to_datetime(cfg['start_date'])
        end = pd.to_datetime(cfg['end_date'])
        
        date_range = pd.date_range(start, end, freq='D')
        n_days = len(date_range)
        
        # Generate base sales data
        np.random.seed(42)
        
        sales_records = []
        for store_id in range(1, n_stores + 1):
            for sku_id in range(101, 101 + n_skus):
                base_sales = np.random.uniform(50, 200)
                trend = np.linspace(0, 50, n_days)
                seasonality = 30 * np.sin(2 * np.pi * np.arange(n_days) / 365)
                noise = np.random.normal(0, 15, n_days)
                
                sales = base_sales + trend + seasonality + noise
                sales = np.maximum(sales, 0)
                
                for i, date in enumerate(date_range):
                    sales_records.append({
                        'date': date,
                        'store_id': store_id,
                        'sku_id': sku_id,
                        'sales': sales[i],
                        'units_sold': int(sales[i] / 20)
                    })
        
        df_sales = pd.DataFrame(sales_records)
        
        # Generate pricing data
        pricing_records = []
        for store_id in range(1, n_stores + 1):
            for sku_id in range(101, 101 + n_skus):
                base_price = np.random.uniform(10, 40)
                
                for date in date_range:
                    price_variation = np.random.uniform(-2, 2)
                    pricing_records.append({
                        'date': date,
                        'store_id': store_id,
                        'sku_id': sku_id,
                        'price': base_price + price_variation,
                        'cost': (base_price + price_variation) * 0.6
                    })
        
        df_pricing = pd.DataFrame(pricing_records)
        
        # Generate promotions data
        promo_records = []
        for store_id in range(1, n_stores + 1):
            for sku_id in range(101, 101 + n_skus):
                # Generate 4-8 promotions per year per SKU
                n_promos = np.random.randint(4, 9)
                promo_dates = np.random.choice(date_range, n_promos, replace=False)
                
                for promo_start in promo_dates:
                    duration = np.random.randint(3, 14)
                    discount = np.random.uniform(0.10, 0.40)
                    
                    for day in range(duration):
                        promo_date = promo_start + timedelta(days=day)
                        if promo_date <= end:
                            promo_records.append({
                                'date': promo_date,
                                'store_id': store_id,
                                'sku_id': sku_id,
                                'promotion_active': 1,
                                'discount_pct': discount,
                                'promo_type': np.random.choice(['BOGO', 'Percentage', 'Fixed'])
                            })
        
        df_promotions = pd.DataFrame(promo_records)
        
        # Generate competitor pricing
        competitor_records = []
        for sku_id in range(101, 101 + n_skus):
            base_comp_price = np.random.uniform(10, 40)
            
            for date in date_range:
                price_var = np.random.uniform(-3, 3)
                competitor_records.append({
                    'date': date,
                    'sku_id': sku_id,
                    'competitor_price': base_comp_price + price_var,
                    'competitor_promo': np.random.choice([0, 1], p=[0.8, 0.2])
                })
        
        df_competitor = pd.DataFrame(competitor_records)
        
        # Generate marketing spend
        marketing_records = []
        for store_id in range(1, n_stores + 1):
            for date in date_range:
                marketing_records.append({
                    'date': date,
                    'store_id': store_id,
                    'marketing_spend': np.random.uniform(500, 5000),
                    'channel': np.random.choice(['Digital', 'TV', 'Print', 'Social'])
                })
        
        df_marketing = pd.DataFrame(marketing_records)
        
        # Generate macroeconomic indicators
        macro_records = []
        base_cpi = 250
        base_unemployment = 5.0
        
        for i, date in enumerate(date_range):
            cpi_trend = i * 0.002
            macro_records.append({
                'date': date,
                'cpi': base_cpi + cpi_trend + np.random.uniform(-2, 2),
                'unemployment_rate': base_unemployment + np.random.uniform(-0.5, 0.5),
                'consumer_confidence': np.random.uniform(90, 110),
                'gdp_growth': np.random.uniform(1.5, 3.5)
            })
        
        df_macro = pd.DataFrame(macro_records)
        
        # Save to CSV
        output_path = Path(self.config['data']['synthetic_path'])
        output_path.mkdir(parents=True, exist_ok=True)
        
        datasets = {
            'sales': df_sales,
            'pricing': df_pricing,
            'promotions': df_promotions,
            'competitor': df_competitor,
            'marketing': df_marketing,
            'macro': df_macro
        }
        
        for name, df in datasets.items():
            file_path = output_path / f"{name}.csv"
            df.to_csv(file_path, index=False)
            logger.info(f"Saved {name} data: {len(df)} records to {file_path}")
        
        return datasets
    
    def load_sales_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load sales transaction data"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "sales.csv"
        else:
            path = self.data_path / "sales.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded sales data: {len(df)} records")
        return df
    
    def load_pricing_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load pricing data"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "pricing.csv"
        else:
            path = self.data_path / "pricing.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded pricing data: {len(df)} records")
        return df
    
    def load_promotions_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load promotions data"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "promotions.csv"
        else:
            path = self.data_path / "promotions.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded promotions data: {len(df)} records")
        return df
    
    def load_competitor_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load competitor intelligence data"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "competitor.csv"
        else:
            path = self.data_path / "competitor.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded competitor data: {len(df)} records")
        return df
    
    def load_marketing_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load marketing spend data"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "marketing.csv"
        else:
            path = self.data_path / "marketing.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded marketing data: {len(df)} records")
        return df
    
    def load_macro_data(self, source: str = "synthetic") -> pd.DataFrame:
        """Load macroeconomic indicators"""
        if source == "synthetic":
            path = Path(self.config['data']['synthetic_path']) / "macro.csv"
        else:
            path = self.data_path / "macro.csv"
        
        df = pd.read_csv(path, parse_dates=['date'])
        logger.info(f"Loaded macro data: {len(df)} records")
        return df
    
    def load_all_data(self, source: str = "synthetic") -> Dict[str, pd.DataFrame]:
        """Load all datasets"""
        return {
            'sales': self.load_sales_data(source),
            'pricing': self.load_pricing_data(source),
            'promotions': self.load_promotions_data(source),
            'competitor': self.load_competitor_data(source),
            'marketing': self.load_marketing_data(source),
            'macro': self.load_macro_data(source)
        }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Retail Data Loader")
    parser.add_argument("--generate-synthetic", action="store_true",
                       help="Generate synthetic dataset")
    parser.add_argument("--config", default="config/config.yaml",
                       help="Path to config file")
    
    args = parser.parse_args()
    
    loader = DataLoader(config_path=args.config)
    
    if args.generate_synthetic:
        datasets = loader.generate_synthetic_data()
        print(f"Generated {len(datasets)} datasets successfully")
        for name, df in datasets.items():
            print(f"  - {name}: {len(df)} records")
    else:
        data = loader.load_all_data()
        print(f"Loaded {len(data)} datasets")
