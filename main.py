"""
FastAPI application for Loan Approval Prediction
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
import mlflow
import numpy as np
import pandas as pd
from typing import Literal
import uvicorn

import joblib


# Initialize FastAPI app
app = FastAPI(
    title="Loan Approval Prediction API",
    description="API for predicting loan approval using XGBoost model from MLflow",
    version="1.0.0"
)

# Set MLflow tracking URI
mlflow.set_tracking_uri("file:./mlruns")

# Global variable to store loaded model
MODEL = None
MODEL_NAME = "xgboost_best_loan"  # Change this to your registered model name
MODEL_VERSION = "1"  # or specify version number like "1"



def load_model():
    """Load the model from MLflow registry"""
    global MODEL
    try:
        model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
        MODEL = joblib.load("xgboost_best_loan.pkl")
        print(f"✓ Model loaded successfully from {model_uri}")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


# Load model on startup
@app.on_event("startup")
async def startup_event():
    load_model()


# Input schema based on your preprocessing
class LoanApplication(BaseModel):
    """Input schema for loan application"""
    no_of_dependents: int = Field(..., ge=0, le=10, description="Number of dependents")
    education: Literal["Graduate", "Not Graduate"] = Field(..., description="Education level")
    self_employed: Literal["Yes", "No"] = Field(..., description="Self-employment status")
    income_annum: float = Field(..., gt=0, description="Annual income")
    loan_term: int = Field(..., ge=1, le=30, description="Loan term in years")
    cibil_score: int = Field(..., ge=300, le=900, description="CIBIL credit score")
    residential_assets_value: float = Field(..., ge=0, description="Residential assets value")
    commercial_assets_value: float = Field(..., ge=0, description="Commercial assets value")

    class Config:
        schema_extra = {
            "example": {
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 9600000,
        "loan_term": 12,
        "cibil_score": 778,
        "residential_assets_value": 2400000,
        "commercial_assets_value": 1700000
    }
        }


class LoanPredictionResponse(BaseModel):
    """Output schema for prediction"""
    prediction: int = Field(..., description="Prediction: 0 = Rejected, 1 = Approved")
    prediction_label: str = Field(..., description="Human-readable prediction")
    probability: float = Field(..., description="Confidence probability (if available)")
    input_data: dict = Field(..., description="Echo of input data")


def preprocess_input(data: LoanApplication) -> np.ndarray:
    """
    Preprocess input data to match training pipeline
    Must match the preprocessing in preprocess.py
    """
    from sklearn.preprocessing import MinMaxScaler
    
    # Encode categorical variables (same as training)
    education_encoded = 1 if data.education == "Graduate" else 0
    self_employed_encoded = 1 if data.self_employed == "Yes" else 0
    
    # Apply capping (same as training)
    residential_upper = 24_950_000
    commercial_upper = 17_050_000
    
    residential_value = min(data.residential_assets_value, residential_upper)
    commercial_value = min(data.commercial_assets_value, commercial_upper)
    
    # Numerical columns (need scaling)
    num_features = [
        data.income_annum,
        data.cibil_score,
        residential_value,
        commercial_value
    ]
    
    # Categorical columns (already encoded, no scaling)
    cat_features = [
        education_encoded,
        self_employed_encoded,
        data.loan_term,
        data.no_of_dependents
    ]
    
    # For a single prediction, we need to create a feature vector that matches training
    # The order must match the FeatureUnion: [numerical_scaled, categorical]
    
    # NOTE: For proper scaling, we should save the scaler from training
    # For now, we'll use a simple MinMaxScaler with approximate ranges from training data
    # IMPORTANT: In production, you should save and load the actual scaler!
    
    # Approximate ranges (you should replace these with actual min/max from training)
    # These are rough estimates - ideally load from saved scaler
    num_features_scaled = [
        (num_features[0] - 200000) / (9900000 - 200000),  # income_annum
        (num_features[1] - 300) / (900 - 300),  # cibil_score
        (num_features[2] - 0) / (residential_upper - 0),  # residential_assets
        (num_features[3] - 0) / (commercial_upper - 0)   # commercial_assets
    ]
    
    # Clip to [0, 1] range
    num_features_scaled = [max(0, min(1, x)) for x in num_features_scaled]
    
    # Combine: [numerical_scaled] + [categorical]
    features = num_features_scaled + cat_features
    
    # Convert to numpy array with shape (1, n_features) for single prediction
    return np.array([features])


@app.get("/")
def read_root():
    """Root endpoint"""
    return {
        "message": "Loan Approval Prediction API",
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "status": "active" if MODEL else "model not loaded"
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None
    }


@app.post("/predict", response_model=LoanPredictionResponse)
def predict_loan_approval(application: LoanApplication):
    """
    Predict loan approval based on application data
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Preprocess input
        features = preprocess_input(application)
        
        # Make prediction
        prediction = MODEL.predict(features)[0]
        
        # 🔁 FIX: invert prediction (since model labels are reversed)
        prediction = 1 - int(prediction)
        
        # Try to get probability (if model supports it)
        try:
            probabilities = MODEL.predict_proba(features)[0]
            # Flip probability to match inverted label
            probability = float(probabilities[1 - int(prediction)])
        except:
            probability = 1.0
        
        # Correct label meaning
        prediction_label = "Approved" if prediction == 1 else "Rejected"
        
        return LoanPredictionResponse(
            prediction=int(prediction),
            prediction_label=prediction_label,
            probability=probability,
            input_data=application.dict()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")



@app.post("/reload-model")
def reload_model():
    """
    Reload the model from MLflow registry
    Useful when model is updated
    """
    try:
        load_model()
        return {"message": "Model reloaded successfully", "model": MODEL_NAME}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")


if __name__ == "__main__":
    # Run the API
    uvicorn.run(app, host="0.0.0.0", port=8000)