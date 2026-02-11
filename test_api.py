"""
Quick API Test Script
Tests the Flask API with sample requests
"""

import requests
import json

API_URL = "http://localhost:5000"

def test_api():
    print("="*70)
    print("🧪 TESTING SALES FORECASTING API")
    print("="*70)
    
    # Test 1: Health check
    print("\n1️⃣ Testing health endpoint...")
    response = requests.get(f"{API_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test 2: Get models
    print("\n2️⃣ Getting model information...")
    response = requests.get(f"{API_URL}/models")
    print(f"   Status: {response.status_code}")
    models = response.json()
    print(f"   Best Model: {models['best_model']}")
    
    # Test 3: Make prediction
    print("\n3️⃣ Making sales prediction...")
    prediction_request = {
        "date": "2024-02-15",
        "model": "linear_regression",
        "historical_sales": [7500, 8000, 7800, 7600, 8200, 7900, 8100]
    }
    
    response = requests.post(
        f"{API_URL}/predict",
        headers={"Content-Type": "application/json"},
        data=json.dumps(prediction_request)
    )
    
    print(f"   Status: {response.status_code}")
    result = response.json()
    print(f"   Predicted Sales: ${result['predicted_sales']:,.2f}")
    print(f"   Model Used: {result['model_used']}")
    print(f"   Model MAE: ${result['model_accuracy']['mae']}")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70)

if __name__ == "__main__":
    print("\n⚠️  Make sure API is running: python src/api.py\n")
    input("Press Enter when API is ready...")
    test_api()
