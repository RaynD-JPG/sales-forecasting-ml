"""
Feature Engineering for Sales Forecasting
Creates advanced time-series features for ML models
"""

import pandas as pd
import numpy as np

def create_lag_features(df, column='sales', lags=[1, 7, 14, 30]):
    """Create lag features (previous day values)"""
    for lag in lags:
        df[f'{column}_lag_{lag}'] = df[column].shift(lag)
    return df

def create_rolling_features(df, column='sales', windows=[7, 14, 30]):
    """Create rolling window statistics"""
    for window in windows:
        df[f'{column}_rolling_mean_{window}'] = df[column].shift(1).rolling(window=window).mean()
        df[f'{column}_rolling_std_{window}'] = df[column].shift(1).rolling(window=window).std()
    return df

def create_time_features(df, date_column='date'):
    """Create comprehensive time-based features"""
    df[date_column] = pd.to_datetime(df[date_column])
    
    # Already have some, but let's ensure they're all there
    df['day_of_week'] = df[date_column].dt.dayofweek
    df['day_of_month'] = df[date_column].dt.day
    df['month'] = df[date_column].dt.month
    df['quarter'] = df[date_column].dt.quarter
    df['day_of_year'] = df[date_column].dt.dayofyear
    df['week_of_year'] = df[date_column].dt.isocalendar().week
    
    # Weekend flag
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Month flags
    df['is_month_start'] = df[date_column].dt.is_month_start.astype(int)
    df['is_month_end'] = df[date_column].dt.is_month_end.astype(int)
    
    # Season flags
    df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
    df['is_spring'] = df['month'].isin([3, 4, 5]).astype(int)
    df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
    df['is_fall'] = df['month'].isin([9, 10, 11]).astype(int)
    
    # Cyclical encoding for month and day of week
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df

def engineer_features(data_path='../data/sales_data.csv', save_path='../data/sales_features.csv'):
    """
    Complete feature engineering pipeline
    """
    print("🔧 Starting feature engineering...")
    
    # Load data
    df = pd.read_csv(data_path)
    print(f"📊 Loaded {len(df)} records")
    
    # Create time features
    df = create_time_features(df)
    print("✅ Created time features")
    
    # Create lag features
    df = create_lag_features(df, column='sales', lags=[1, 7, 14, 30])
    print("✅ Created lag features")
    
    # Create rolling features
    df = create_rolling_features(df, column='sales', windows=[7, 14, 30])
    print("✅ Created rolling features")
    
    # Drop rows with NaN (from lag/rolling windows)
    df_clean = df.dropna()
    print(f"📉 Removed {len(df) - len(df_clean)} rows with missing values")
    print(f"📊 Final dataset: {len(df_clean)} records with {len(df_clean.columns)} features")
    
    # Save
    df_clean.to_csv(save_path, index=False)
    print(f"💾 Saved features to: {save_path}")
    
    # Feature summary
    feature_cols = [col for col in df_clean.columns if col not in ['date', 'sales']]
    print(f"\n📋 Feature count: {len(feature_cols)}")
    print("Features created:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i}. {col}")
    
    return df_clean

if __name__ == "__main__":
    df = engineer_features(
        data_path='../data/sales_data.csv',
        save_path='../data/sales_features.csv'
    )
    
    print("\n✨ Sample of engineered features:")
    print(df[['date', 'sales', 'sales_lag_1', 'sales_lag_7', 'sales_rolling_mean_7']].head())
