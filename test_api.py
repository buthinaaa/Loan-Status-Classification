"""
Script to test the FastAPI endpoints
"""
import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"

def test_root():
    """Test root endpoint"""
    print("\n" + "="*60)
    print("Testing Root Endpoint")
    print("="*60)
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_health():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check Endpoint")
    print("="*60)
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_predict_approved():
    """Test prediction with data likely to be approved"""
    print("\n" + "="*60)
    print("Testing Prediction - Likely APPROVED")
    print("="*60)
    
    data = {
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 9600000,
        "loan_term": 12,
        "cibil_score": 778,
        "residential_assets_value": 2400000,
        "commercial_assets_value": 1700000
    }
    
    print(f"Input Data:")
    print(json.dumps(data, indent=2))
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"\nStatus Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))


def test_predict_rejected():
    """Test prediction with data likely to be rejected"""
    print("\n" + "="*60)
    print("Testing Prediction - Likely REJECTED")
    print("="*60)
    
    data = {
        "no_of_dependents": 5,
        "education": "Not Graduate",
        "self_employed": "Yes",
        "income_annum": 300000,
        "loan_term": 20,
        "cibil_score": 400,
        "residential_assets_value": 100000,
        "commercial_assets_value": 50000
    }
    
    print(f"Input Data:")
    print(json.dumps(data, indent=2))
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"\nStatus Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))


def test_batch_predict():
    """Test batch prediction"""
    print("\n" + "="*60)
    print("Testing Batch Prediction")
    print("="*60)
    
    data = [
        {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 9600000,
            "loan_term": 12,
            "cibil_score": 778,
            "residential_assets_value": 2400000,
            "commercial_assets_value": 1700000
        },
        {
            "no_of_dependents": 5,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 300000,
            "loan_term": 20,
            "cibil_score": 400,
            "residential_assets_value": 100000,
            "commercial_assets_value": 50000
        },
        {
            "no_of_dependents": 1,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 5000000,
            "loan_term": 10,
            "cibil_score": 750,
            "residential_assets_value": 5000000,
            "commercial_assets_value": 2000000
        }
    ]
    
    response = requests.post(f"{BASE_URL}/predict/batch", json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))


def test_invalid_input():
    """Test with invalid input"""
    print("\n" + "="*60)
    print("Testing Invalid Input")
    print("="*60)
    
    data = {
        "no_of_dependents": -1,  # Invalid: negative
        "education": "PhD",  # Invalid: not in allowed values
        "self_employed": "Maybe",  # Invalid
        "income_annum": -1000,  # Invalid: negative
        "loan_term": 50,  # Invalid: too high
        "cibil_score": 1000,  # Invalid: too high
        "residential_assets_value": 100000,
        "commercial_assets_value": 50000
    }
    
    print(f"Input Data (intentionally invalid):")
    print(json.dumps(data, indent=2))
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"\nStatus Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    print("="*60)
    print("FastAPI Loan Approval API - Test Suite")
    print("="*60)
    print("\nMake sure the API is running on http://localhost:8000")
    print("Start it with: uvicorn main:app --reload")
    print("\nPress Enter to continue...")
    input()
    
    try:
        # Run all tests
        test_root()
        test_health()
        test_predict_approved()
        test_predict_rejected()
        test_batch_predict()
        test_invalid_input()
        
        print("\n" + "="*60)
        print("✅ All tests completed!")
        print("="*60)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to API")
        print("Make sure the API is running on http://localhost:8000")
        print("Start it with: uvicorn main:app --reload")
    except Exception as e:
        print(f"\n❌ Error: {e}")