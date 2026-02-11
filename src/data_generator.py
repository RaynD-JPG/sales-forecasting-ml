"""
Sales Data Generator
Generates realistic synthetic sales data with seasonality, trends, and noise
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sales_data(n_days=730, start_date='2022-01-01', save_path='data/sales_data.csv'):
    """
    Generate synthetic daily sales data with realistic patterns
    
    Args:
        n_days: Number of days of data to generate (default 730 = 2 years)
        start_date: Starting date for the dataset
        save_path: Path to save the generated CSV
    
    Returns:
        DataFrame with sales data
    """
    np.random.seed(42)  # For reproducibility
    
    # Generate date range
    start = datetime.strptime(start_date, '%Y-%m-%d')
    dates = [start + timedelta(days=i) for i in range(n_days)]
    
    # Base sales amount
    base_sales = 5000
    
    # Create time features
    day_of_week = [date.weekday() for date in dates]
    month = [date.month for date in dates]
    day_of_month = [date.day for date in dates]
    
    # Initialize sales array
    sales = np.zeros(n_days)
    
    for i in range(n_days):
        # 1. Base amount
        daily_sales = base_sales
        
        # 2. Trend (gradual increase over time)
        trend = (i / n_days) * 2000  # Grows by $2000 over the period
        daily_sales += trend
        
        # 3. Seasonality (yearly cycle)
        seasonality = 1500 * np.sin(2 * np.pi * i / 365)
        daily_sales += seasonality
        
        # 4. Day of week effect (weekends higher)
        if day_of_week[i] in [5, 6]:  # Saturday, Sunday
            daily_sales *= 1.3
        elif day_of_week[i] in [0, 4]:  # Monday, Friday
            daily_sales *= 1.1
        
        # 5. Month effect (December spike for holidays)
        if month[i] == 12:
            daily_sales *= 1.4
        elif month[i] in [6, 7]:  # Summer boost
            daily_sales *= 1.2
        
        # 6. End of month spike (payday effect)
        if day_of_month[i] >= 25:
            daily_sales *= 1.15
        
        # 7. Random noise (real-world variability)
        noise = np.random.normal(0, 500)
        daily_sales += noise
        
        # 8. Occasional promotions (random spikes)
        if np.random.random() < 0.05:  # 5% chance of promotion
            daily_sales *= np.random.uniform(1.5, 2.0)
        
        # Ensure no negative sales
        sales[i] = max(daily_sales, 0)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'sales': sales.round(2),
        'day_of_week': day_of_week,
        'month': month,
        'day_of_month': day_of_month,
        'is_weekend': [1 if dow in [5, 6] else 0 for dow in day_of_week],
        'is_holiday_season': [1 if m == 12 else 0 for m in month],
        'is_summer': [1 if m in [6, 7, 8] else 0 for m in month]
    })
    
    # Add some derived features
    df['day_of_year'] = df['date'].dt.dayofyear
    df['quarter'] = df['date'].dt.quarter
    
    # Save to CSV
    df.to_csv(save_path, index=False)
    
    print(f"✅ Generated {n_days} days of sales data")
    print(f"📊 Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"💰 Sales range: ${df['sales'].min():.2f} to ${df['sales'].max():.2f}")
    print(f"📈 Average daily sales: ${df['sales'].mean():.2f}")
    print(f"💾 Saved to: {save_path}")
    
    return df

if __name__ == "__main__":
    # Generate 2 years of data (730 days)
    import os
    os.makedirs('../data', exist_ok=True)
    df = generate_sales_data(n_days=730, start_date='2022-01-01', save_path='../data/sales_data.csv')
    
    # Display first few rows
    print("\n📋 Sample data:")
    print(df.head(10))
    
    # Basic statistics
    print("\n📊 Statistics:")
    print(df[['sales', 'day_of_week', 'month']].describe())
