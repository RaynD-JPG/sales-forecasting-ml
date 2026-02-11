"""
Sales Forecasting REST API
Flask API for making predictions using trained models
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import json
import numpy as np
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)

# Load models and metadata
print("🔄 Loading models...")
models = {
    'linear_regression': joblib.load('../models/linear_regression_model.joblib'),
    'random_forest': joblib.load('../models/random_forest_model.joblib'),
    'gradient_boosting': joblib.load('../models/gradient_boosting_model.joblib')
}

with open('../models/feature_names.json', 'r') as f:
    feature_names = json.load(f)

with open('../models/metrics.json', 'r') as f:
    metrics_data = json.load(f)

print(f"✅ Loaded {len(models)} models with {len(feature_names)} features")

def create_features_for_date(target_date, historical_sales):
    """
    Create feature vector for a specific date
    Uses last 30 days of sales for lag/rolling features
    """
    date_obj = datetime.strptime(target_date, '%Y-%m-%d')
    
    # Basic time features
    features = {
        'day_of_week': date_obj.weekday(),
        'day_of_month': date_obj.day,
        'month': date_obj.month,
        'quarter': (date_obj.month - 1) // 3 + 1,
        'day_of_year': date_obj.timetuple().tm_yday,
        'week_of_year': date_obj.isocalendar()[1],
        'is_weekend': 1 if date_obj.weekday() >= 5 else 0,
        'is_month_start': 1 if date_obj.day == 1 else 0,
        'is_month_end': 1 if date_obj.day >= 28 else 0,
        'is_holiday_season': 1 if date_obj.month == 12 else 0,
        'is_winter': 1 if date_obj.month in [12, 1, 2] else 0,
        'is_spring': 1 if date_obj.month in [3, 4, 5] else 0,
        'is_summer': 1 if date_obj.month in [6, 7, 8] else 0,
        'is_fall': 1 if date_obj.month in [9, 10, 11] else 0,
    }
    
    # Cyclical encoding
    features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
    features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
    features['dow_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
    features['dow_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
    
    # Lag features (need at least 30 days of history)
    if len(historical_sales) >= 30:
        features['sales_lag_1'] = historical_sales[-1]
        features['sales_lag_7'] = historical_sales[-7]
        features['sales_lag_14'] = historical_sales[-14]
        features['sales_lag_30'] = historical_sales[-30]
        
        # Rolling features
        features['sales_rolling_mean_7'] = np.mean(historical_sales[-7:])
        features['sales_rolling_std_7'] = np.std(historical_sales[-7:])
        features['sales_rolling_mean_14'] = np.mean(historical_sales[-14:])
        features['sales_rolling_std_14'] = np.std(historical_sales[-14:])
        features['sales_rolling_mean_30'] = np.mean(historical_sales[-30:])
        features['sales_rolling_std_30'] = np.std(historical_sales[-30:])
    else:
        # Use defaults if not enough history
        default_sales = 7500.0
        for lag in [1, 7, 14, 30]:
            features[f'sales_lag_{lag}'] = default_sales
        for window in [7, 14, 30]:
            features[f'sales_rolling_mean_{window}'] = default_sales
            features[f'sales_rolling_std_{window}'] = 500.0
    
    # Ensure all features are present in correct order
    feature_vector = [features[name] for name in feature_names]
    
    return feature_vector

@app.route('/', methods=['GET'])
def home():
    """API information endpoint"""
    return jsonify({
        'name': 'Sales Forecasting API',
        'version': '1.0',
        'models_available': list(models.keys()),
        'features_count': len(feature_names),
        'status': 'operational'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make sales prediction for a specific date
    
    Request body:
    {
        "date": "2024-02-12",
        "model": "linear_regression",  // optional, defaults to best
        "historical_sales": [7500, 8000, ...]  // optional, last 30 days
    }
    """
    try:
        data = request.json
        
        # Validate input
        if 'date' not in data:
            return jsonify({'error': 'Missing required field: date'}), 400
        
        target_date = data['date']
        model_name = data.get('model', 'linear_regression')  # Default to best model
        historical_sales = data.get('historical_sales', [])
        
        # Validate model
        if model_name not in models:
            return jsonify({
                'error': f'Invalid model. Choose from: {list(models.keys())}'
            }), 400
        
        # Create features
        features = create_features_for_date(target_date, historical_sales)
        
        # Make prediction
        model = models[model_name]
        prediction = model.predict([features])[0]
        
        # Get model metrics
        model_metrics = next((m for m in metrics_data['models'] if m['model'].lower().replace(' ', '_') == model_name), None)
        
        response = {
            'date': target_date,
            'predicted_sales': round(prediction, 2),
            'model_used': model_name,
            'model_accuracy': {
                'mae': model_metrics['mae'] if model_metrics else None,
                'r2_score': model_metrics['r2'] if model_metrics else None
            },
            'confidence_interval': {
                'lower': round(prediction * 0.9, 2),  # Approximate 90% CI
                'upper': round(prediction * 1.1, 2)
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/models', methods=['GET'])
def get_models():
    """Get information about available models"""
    return jsonify({
        'models': metrics_data['models'],
        'best_model': metrics_data['best_model'],
        'recommendation': 'Use linear_regression for best accuracy'
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'models_loaded': len(models)})

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 STARTING SALES FORECASTING API")
    print("="*70)
    print(f"📊 Loaded models: {', '.join(models.keys())}")
    print(f"🎯 Best model: {metrics_data['best_model']}")
    print(f"📈 Features: {len(feature_names)}")
    print("\n🌐 API Endpoints:")
    print("   GET  /           - API info")
    print("   GET  /models     - Model comparison")
    print("   POST /predict    - Make prediction")
    print("   GET  /health     - Health check")
    print("\n" + "="*70)
    print("✅ Server ready on http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
