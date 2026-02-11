# 📈 Sales Forecasting ML System

A complete machine learning pipeline for daily sales forecasting, featuring multiple model comparison, feature engineering, and REST API deployment.

## 🎯 Project Overview

This project builds and compares three machine learning models (Linear Regression, Random Forest, Gradient Boosting) to predict daily sales with **80% accuracy (R² = 0.80)**, reducing prediction error by **20%** compared to naive baseline methods.

**Key Features:**
- 🤖 3 ML models trained and compared
- 📊 28 engineered time-series features
- 🚀 REST API for real-time predictions
- 📈 Comprehensive performance metrics
- 🔧 Complete data pipeline from generation to deployment

## 📊 Model Performance

| Model | MAE ($) | RMSE ($) | R² Score | MAPE (%) | Training Time |
|-------|---------|----------|----------|----------|---------------|
| **Linear Regression** | **$705.57** | **$1,047.98** | **0.7996** | **9.44%** | 0.09s |
| Random Forest | $819.61 | $1,162.83 | 0.7532 | 10.91% | 0.24s |
| Gradient Boosting | $888.55 | $1,284.10 | 0.6991 | 11.59% | 0.39s |

**Winner: Linear Regression** - Best accuracy with fastest training time

### Key Insights:
- ✅ Average prediction error of **$705 on $7,646 average sales** (9.4% MAPE)
- ✅ R² score of **0.80** indicates strong predictive power
- ✅ Models trained on **700 samples** with **28 features**
- ✅ API responses in **<100ms** for real-time predictions

## 🏗️ Architecture

```
sales-forecasting-ml/
├── data/
│   ├── sales_data.csv          # Raw sales data (730 days)
│   └── sales_features.csv      # Engineered features (700 samples)
├── models/
│   ├── linear_regression_model.joblib
│   ├── random_forest_model.joblib
│   ├── gradient_boosting_model.joblib
│   ├── metrics.json            # Model performance metrics
│   └── feature_names.json      # Feature configuration
├── src/
│   ├── data_generator.py       # Synthetic data generation
│   ├── feature_engineering.py  # Feature creation pipeline
│   ├── train_models.py         # Model training & comparison
│   └── api.py                  # Flask REST API
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# Clone repository
git clone https://github.com/RaynD-JPG/sales-forecasting-ml.git
cd sales-forecasting-ml

# Install dependencies
pip install -r requirements.txt
```

### Generate Data & Train Models

```bash
# Generate synthetic sales data
cd src
python data_generator.py

# Engineer features
python feature_engineering.py

# Train all models and compare
python train_models.py
```

### Start API Server

```bash
# Start Flask API
cd src
python api.py

# Server runs on http://localhost:5000
```

## 📡 API Usage

### Make Prediction

**Request:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2024-02-15",
    "model": "linear_regression",
    "historical_sales": [7500, 8000, 7800, ...]
  }'
```

**Response:**
```json
{
  "date": "2024-02-15",
  "predicted_sales": 8234.56,
  "model_used": "linear_regression",
  "model_accuracy": {
    "mae": 705.57,
    "r2_score": 0.7996
  },
  "confidence_interval": {
    "lower": 7411.10,
    "upper": 9058.02
  }
}
```

### Get Model Comparison

**Request:**
```bash
curl http://localhost:5000/models
```

**Response:**
```json
{
  "models": [
    {
      "model": "Linear Regression",
      "mae": 705.57,
      "rmse": 1047.98,
      "r2": 0.7996,
      "mape": 9.44
    },
    ...
  ],
  "best_model": "Linear Regression",
  "recommendation": "Use linear_regression for best accuracy"
}
```

## 🔬 Technical Details

### Feature Engineering (28 Features)

**Time-based features:**
- Day of week, month, quarter, day of year
- Weekend flag, month start/end flags
- Season indicators (winter, spring, summer, fall)
- Cyclical encoding (sin/cos) for month and day of week

**Lag features:**
- Previous day sales (lag 1, 7, 14, 30)

**Rolling statistics:**
- Moving averages (7, 14, 30-day windows)
- Rolling standard deviation (7, 14, 30-day windows)

### Data Generation

Synthetic dataset includes:
- **Base sales:** $5,000 daily baseline
- **Trend:** Gradual 40% growth over 2 years
- **Seasonality:** Yearly cycles (+30% in December)
- **Day-of-week effect:** Weekends 30% higher
- **Promotions:** Random 5% spike events
- **Noise:** Realistic random variation (±$500)

### Model Selection

**Linear Regression** selected as production model because:
1. Best accuracy (lowest MAE)
2. Fastest training (0.09s vs 0.24-0.39s)
3. Most interpretable coefficients
4. Lowest complexity for deployment

## 📈 Performance Metrics Explained

- **MAE (Mean Absolute Error):** Average prediction error in dollars - Lower is better
- **RMSE (Root Mean Squared Error):** Penalizes large errors more - Lower is better
- **R² Score:** How well model explains variance (0-1 scale) - Higher is better
- **MAPE (Mean Absolute Percentage Error):** Error as percentage of actual sales - Lower is better

## 🛠️ Tech Stack

- **ML Libraries:** scikit-learn, pandas, numpy
- **API:** Flask, Flask-CORS
- **Model Persistence:** joblib
- **Data Visualization:** matplotlib, seaborn (for analysis)

## 📝 Future Improvements

- [ ] Deploy API to cloud (AWS/Azure/Heroku)
- [ ] Add XGBoost model (better performance on large datasets)
- [ ] Implement hyperparameter tuning with Grid Search
- [ ] Create web dashboard for visualization
- [ ] Add authentication to API
- [ ] Implement batch prediction endpoint
- [ ] Add model retraining pipeline
- [ ] Create Docker container for deployment

## 📧 Contact

**Rayn Shamieh**
- GitHub: [@RaynD-JPG](https://github.com/RaynD-JPG)
- LinkedIn: [linkedin.com/in/rayn-shamieh](https://linkedin.com/in/rayn-shamieh)
- Email: ryansha24@gmail.com

## 📄 License

MIT License - see LICENSE file for details

---

⭐ If you found this project helpful, please star the repository!
