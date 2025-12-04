"""
Disease Prediction API Server
Flask backend for the Disease Symptom Checker application
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import json
from pathlib import Path

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)  # Enable CORS for frontend communication

# Global variables for models and data
models = {}
label_encoder = None
symptom_columns = []
disease_names = []

# Paths
MODEL_DIR = Path('saved_models')
DATA_DIR = Path('ML-OPTMISIED')


def load_models():
    """Load all trained models and preprocessors"""
    global models, label_encoder, symptom_columns, disease_names
    
    try:
        print("🔄 Loading models...")
        
        # Load label encoder
        le_path = MODEL_DIR / 'label_encoder.pkl'
        if le_path.exists():
            label_encoder = joblib.load(le_path)
            disease_names = list(label_encoder.classes_)
            print(f"✅ Loaded label encoder with {len(disease_names)} diseases")
        
        # Load stacking model (primary model)
        stacking_path = MODEL_DIR / 'stacking_model.pkl'
        if stacking_path.exists():
            models['stacking'] = joblib.load(stacking_path)
            print("✅ Loaded stacking ensemble model")
        
        # Load base models (fallback)
        for model_name in ['random_forest', 'xgboost', 'lightgbm', 'catboost']:
            model_path = MODEL_DIR / f'{model_name}_model.pkl'
            if model_path.exists():
                models[model_name] = joblib.load(model_path)
                print(f"✅ Loaded {model_name} model")
        
        # Load symptom columns from training data
        train_path = DATA_DIR / 'Training.csv'
        if train_path.exists():
            df = pd.read_csv(train_path, nrows=1)
            symptom_columns = [col for col in df.columns if col.strip().rstrip(',') != 'prognosis']
            # Clean column names
            symptom_columns = [col.strip().rstrip(',') for col in symptom_columns]
            print(f"✅ Loaded {len(symptom_columns)} symptom columns")
        
        print("✅ All models loaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading models: {str(e)}")
        return False


@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('frontend', 'index.html')


@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    """Get list of all available symptoms"""
    try:
        return jsonify({
            'success': True,
            'symptoms': symptom_columns,
            'count': len(symptom_columns)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Get list of all diseases"""
    try:
        return jsonify({
            'success': True,
            'diseases': disease_names,
            'count': len(disease_names)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict disease based on symptoms
    
    Expected JSON format:
    {
        "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"],
        "model": "stacking"  # optional, defaults to stacking
    }
    """
    try:
        # Parse request
        data = request.get_json()
        
        if not data or 'symptoms' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing symptoms in request'
            }), 400
        
        selected_symptoms = data['symptoms']
        model_type = data.get('model', 'stacking')
        
        # Validate symptoms
        if not selected_symptoms:
            return jsonify({
                'success': False,
                'error': 'No symptoms provided'
            }), 400
        
        # Create feature vector
        feature_vector = create_feature_vector(selected_symptoms)
        
        # Select model
        model = models.get(model_type, models.get('stacking'))
        if model is None:
            return jsonify({
                'success': False,
                'error': f'Model {model_type} not available'
            }), 500
        
        # Make prediction
        prediction_proba = model.predict_proba([feature_vector])[0]
        
        # Get top 5 predictions
        top_5_indices = np.argsort(prediction_proba)[-5:][::-1]
        top_5_predictions = []
        
        for idx in top_5_indices:
            disease = label_encoder.inverse_transform([idx])[0]
            probability = float(prediction_proba[idx])
            top_5_predictions.append({
                'disease': disease,
                'probability': probability,
                'confidence': f"{probability * 100:.1f}%"
            })
        
        # Get primary prediction
        primary_disease = top_5_predictions[0]['disease']
        primary_confidence = top_5_predictions[0]['probability']
        
        # Calculate confidence level
        confidence_level = get_confidence_level(primary_confidence)
        
        return jsonify({
            'success': True,
            'prediction': {
                'primary_disease': primary_disease,
                'confidence': primary_confidence,
                'confidence_level': confidence_level,
                'top_5_predictions': top_5_predictions
            },
            'model_used': model_type,
            'symptoms_count': len(selected_symptoms)
        })
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        }), 500


def create_feature_vector(selected_symptoms):
    """Create binary feature vector from selected symptoms"""
    feature_vector = np.zeros(len(symptom_columns), dtype=np.int8)
    
    # Normalize symptom names for comparison
    normalized_selected = [s.lower().strip().replace(' ', '_') for s in selected_symptoms]
    
    for i, symptom in enumerate(symptom_columns):
        normalized_symptom = symptom.lower().strip().replace(' ', '_')
        if normalized_symptom in normalized_selected:
            feature_vector[i] = 1
    
    return feature_vector


def get_confidence_level(confidence):
    """Determine confidence level based on probability"""
    if confidence >= 0.8:
        return 'Very High'
    elif confidence >= 0.6:
        return 'High'
    elif confidence >= 0.4:
        return 'Moderate'
    elif confidence >= 0.2:
        return 'Low'
    else:
        return 'Very Low'


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    models_loaded = len(models) > 0
    encoder_loaded = label_encoder is not None
    symptoms_loaded = len(symptom_columns) > 0
    
    return jsonify({
        'status': 'healthy' if (models_loaded and encoder_loaded and symptoms_loaded) else 'unhealthy',
        'models_loaded': len(models),
        'diseases_count': len(disease_names),
        'symptoms_count': len(symptom_columns),
        'available_models': list(models.keys())
    })


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about loaded models"""
    try:
        info = {
            'success': True,
            'models': {},
            'total_diseases': len(disease_names),
            'total_symptoms': len(symptom_columns)
        }
        
        for model_name, model in models.items():
            model_class = type(model).__name__
            info['models'][model_name] = {
                'type': model_class,
                'loaded': True
            }
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    print("="*60)
    print("🏥 Disease Prediction API Server".center(60))
    print("="*60)
    
    # Check if model directory exists
    if not MODEL_DIR.exists():
        print(f"\n⚠️  WARNING: Model directory '{MODEL_DIR}' not found!")
        print("Please run the training notebooks first to generate models.")
        print("Creating directory...")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load models
    if load_models():
        print("\n✅ Server ready to start!")
        print("\n📍 API Endpoints:")
        print("   • GET  /                  - Frontend UI")
        print("   • GET  /api/symptoms      - Get all symptoms")
        print("   • GET  /api/diseases      - Get all diseases")
        print("   • POST /api/predict       - Predict disease")
        print("   • GET  /api/health        - Health check")
        print("   • GET  /api/model-info    - Model information")
        print("\n🚀 Starting server on http://localhost:5000")
        print("="*60)
        
        # Run the app
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n❌ Failed to load models. Please check the error messages above.")
        print("Make sure you have run all training notebooks to generate the models.")
