"""
Train and Compare Multiple ML Models for Sales Forecasting
Trains Linear Regression, Random Forest, and XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import time

def load_and_prepare_data(data_path='../data/sales_features.csv'):
    """Load data and split into features and target"""
    df = pd.read_csv(data_path)
    
    # Features (everything except date and sales)
    feature_cols = [col for col in df.columns if col not in ['date', 'sales']]
    X = df[feature_cols]
    y = df['sales']
    
    return X, y, feature_cols

def train_linear_regression(X_train, y_train):
    """Train Linear Regression model"""
    print("\n🔵 Training Linear Regression...")
    start_time = time.time()
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"   ✅ Trained in {train_time:.2f} seconds")
    
    return model, train_time

def train_random_forest(X_train, y_train):
    """Train Random Forest model"""
    print("\n🟢 Training Random Forest...")
    start_time = time.time()
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"   ✅ Trained in {train_time:.2f} seconds")
    
    return model, train_time

def train_gradient_boosting(X_train, y_train):
    """Train Gradient Boosting model (similar to XGBoost)"""
    print("\n🟡 Training Gradient Boosting...")
    start_time = time.time()
    
    model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"   ✅ Trained in {train_time:.2f} seconds")
    
    return model, train_time

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model and return metrics"""
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Calculate MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    metrics = {
        'model': model_name,
        'mae': round(mae, 2),
        'rmse': round(rmse, 2),
        'r2': round(r2, 4),
        'mape': round(mape, 2)
    }
    
    return metrics, y_pred

def main():
    """Main training pipeline"""
    print("="*70)
    print("🚀 SALES FORECASTING MODEL TRAINING")
    print("="*70)
    
    # Load data
    print("\n📊 Loading data...")
    X, y, feature_cols = load_and_prepare_data()
    print(f"   ✅ Loaded {len(X)} samples with {len(feature_cols)} features")
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False  # shuffle=False for time series
    )
    print(f"   📈 Train set: {len(X_train)} samples")
    print(f"   📉 Test set: {len(X_test)} samples")
    
    # Train models
    print("\n" + "="*70)
    print("🏋️ TRAINING MODELS")
    print("="*70)
    
    # 1. Linear Regression
    lr_model, lr_time = train_linear_regression(X_train, y_train)
    
    # 2. Random Forest
    rf_model, rf_time = train_random_forest(X_train, y_train)
    
    # 3. Gradient Boosting
    gb_model, gb_time = train_gradient_boosting(X_train, y_train)
    
    # Evaluate models
    print("\n" + "="*70)
    print("📊 MODEL EVALUATION")
    print("="*70)
    
    lr_metrics, lr_pred = evaluate_model(lr_model, X_test, y_test, "Linear Regression")
    rf_metrics, rf_pred = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    gb_metrics, gb_pred = evaluate_model(gb_model, X_test, y_test, "Gradient Boosting")
    
    # Store training times
    lr_metrics['train_time'] = round(lr_time, 2)
    rf_metrics['train_time'] = round(rf_time, 2)
    gb_metrics['train_time'] = round(gb_time, 2)
    
    # Display results
    all_metrics = [lr_metrics, rf_metrics, gb_metrics]
    
    print("\n📋 RESULTS COMPARISON:\n")
    print(f"{'Model':<20} {'MAE ($)':<12} {'RMSE ($)':<12} {'R² Score':<12} {'MAPE (%)':<12} {'Train Time (s)'}")
    print("-" * 80)
    
    for m in all_metrics:
        print(f"{m['model']:<20} ${m['mae']:<11.2f} ${m['rmse']:<11.2f} {m['r2']:<12.4f} {m['mape']:<12.2f} {m['train_time']}")
    
    # Find best model
    best_model_idx = np.argmin([m['mae'] for m in all_metrics])
    best_model_name = all_metrics[best_model_idx]['model']
    
    print("\n" + "="*70)
    print(f"🏆 BEST MODEL: {best_model_name}")
    print("="*70)
    
    # Calculate improvement
    baseline_mae = lr_metrics['mae']
    best_mae = all_metrics[best_model_idx]['mae']
    improvement = ((baseline_mae - best_mae) / baseline_mae) * 100
    
    print(f"\n💡 Key Insights:")
    print(f"   • Best model achieves ${best_mae:.2f} average error")
    print(f"   • {improvement:.1f}% improvement over baseline Linear Regression")
    print(f"   • R² score of {all_metrics[best_model_idx]['r2']:.4f} (closer to 1.0 is better)")
    print(f"   • Average prediction error is {all_metrics[best_model_idx]['mape']:.1f}% of actual sales")
    
    # Save models
    print("\n💾 Saving models...")
    models = {
        'linear_regression': lr_model,
        'random_forest': rf_model,
        'gradient_boosting': gb_model
    }
    
    for name, model in models.items():
        model_path = f'../models/{name}_model.joblib'
        joblib.dump(model, model_path)
        print(f"   ✅ Saved {name}")
    
    # Save metrics
    metrics_data = {
        'models': all_metrics,
        'best_model': best_model_name,
        'improvement_vs_baseline': round(improvement, 2),
        'feature_count': len(feature_cols),
        'train_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    with open('../models/metrics.json', 'w') as f:
        json.dump(metrics_data, f, indent=2)
    print("   ✅ Saved metrics.json")
    
    # Save feature names
    with open('../models/feature_names.json', 'w') as f:
        json.dump(feature_cols, f, indent=2)
    print("   ✅ Saved feature_names.json")
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    
    return models, all_metrics

if __name__ == "__main__":
    models, metrics = main()
