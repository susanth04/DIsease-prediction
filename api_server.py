"""
Disease Prediction API Server - XGBoost Model
FastAPI backend using the saved XGBoost model
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
import joblib
import json
import pickle
from pathlib import Path
from typing import List, Dict

app = FastAPI(title="Disease Prediction API", version="1.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor_components = None
original_features = []
disease_classes = []

# Paths
MODEL_DIR = Path('saved_models')
EDA_PATH = Path('eda_results.pkl')


class PredictionRequest(BaseModel):
    symptoms: List[str]


class PredictionResponse(BaseModel):
    success: bool
    predictions: List[Dict]
    selected_symptoms: List[str]


def load_models():
    """Load XGBoost model and all components"""
    global predictor_components, original_features, disease_classes
    
    try:
        print("⏳ Loading XGBoost model...")
        
        # Load label encoder
        label_encoder = joblib.load(MODEL_DIR / 'label_encoder.joblib')
        
        # Load feature selectors
        feature_selectors = joblib.load(MODEL_DIR / 'feature_selectors.joblib')
        
        # Load XGBoost model
        xgb_model = joblib.load(MODEL_DIR / 'xgb_model.joblib')
        
        # Load disease classes
        with open(MODEL_DIR / 'disease_classes.json', 'r') as f:
            disease_classes = json.load(f)
        
        # Load original features from EDA
        with open(EDA_PATH, 'rb') as f:
            eda_data = pickle.load(f)
            original_features = [col for col in eda_data['symptom_cols'] if col != 'Unnamed: 133']
        
        # Store all components
        predictor_components = {
            'label_encoder': label_encoder,
            'variance_selector': feature_selectors['variance_selector'],
            'mi_feature_indices': feature_selectors['mi_feature_indices'],
            'selected_features': feature_selectors['selected_features'],
            'original_features': original_features,
            'xgb_model': xgb_model,
            'disease_classes': disease_classes
        }
        
        print(f"✅ Loaded XGBoost model")
        print(f"   • Diseases: {len(disease_classes)}")
        print(f"   • Input features: {len(original_features)}")
        print(f"   • Selected features: {len(feature_selectors['selected_features'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading models: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def preprocess_features(X):
    """Preprocess input features through variance and MI selection"""
    # Apply variance threshold
    X_var = predictor_components['variance_selector'].transform(X)
    # Apply mutual information feature selection
    X_selected = X_var[:, predictor_components['mi_feature_indices']]
    return X_selected


def create_feature_vector(selected_symptoms: List[str]) -> np.ndarray:
    """Create binary feature vector from selected symptoms"""
    # Initialize feature vector with zeros
    feature_vector = np.zeros((1, len(original_features)))
    
    # Set 1 for selected symptoms
    for symptom in selected_symptoms:
        if symptom in original_features:
            idx = original_features.index(symptom)
            feature_vector[0, idx] = 1
    
    return feature_vector


def predict_disease(symptoms: List[str], top_k: int = 5) -> List[Dict]:
    """Predict disease from symptoms using XGBoost"""
    
    # Create feature vector
    X = create_feature_vector(symptoms)
    
    # Preprocess
    X_processed = preprocess_features(X)
    
    # Predict with XGBoost
    probas = predictor_components['xgb_model'].predict_proba(X_processed)[0]
    
    # Get top-k predictions
    top_k_indices = np.argsort(probas)[-top_k:][::-1]
    
    results = []
    for idx in top_k_indices:
        results.append({
            'disease': disease_classes[idx],
            'probability': float(probas[idx]),
            'confidence': f"{probas[idx]*100:.1f}%"
        })
    
    return results


# ============================================
# API ENDPOINTS
# ============================================

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    success = load_models()
    if not success:
        print("⚠️  Warning: Models failed to load")


@app.get("/")
async def root():
    """Serve frontend"""
    return FileResponse('frontend/index.html')


@app.get("/api/symptoms")
async def get_symptoms():
    """Get list of all available symptoms"""
    try:
        return {
            'success': True,
            'symptoms': original_features,
            'count': len(original_features)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/diseases")
async def get_diseases():
    """Get list of all diseases"""
    try:
        return {
            'success': True,
            'diseases': disease_classes,
            'count': len(disease_classes)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict disease based on symptoms
    
    Request body:
    {
        "symptoms": ["itching", "skin_rash", "vomiting"]
    }
    """
    try:
        if not request.symptoms:
            raise HTTPException(status_code=400, detail="No symptoms provided")
        
        # Get predictions
        predictions = predict_disease(request.symptoms, top_k=5)
        
        return {
            'success': True,
            'predictions': predictions,
            'selected_symptoms': request.symptoms
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        'status': 'healthy',
        'model_loaded': predictor_components is not None,
        'num_symptoms': len(original_features),
        'num_diseases': len(disease_classes)
    }


# Mount static files (for CSS/JS)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print("="*60)
    print("🚀 Starting Disease Prediction API Server")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
