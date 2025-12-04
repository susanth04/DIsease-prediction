
# ============================================
# XGBoost Disease Predictor - Inference Script
# ============================================

import numpy as np
import joblib
import json

def load_xgb_predictor(model_dir='saved_models'):
    """Load XGBoost model components for disease prediction."""
    components = {}

    components['label_encoder'] = joblib.load(f'{model_dir}/label_encoder.joblib')

    feature_selectors = joblib.load(f'{model_dir}/feature_selectors.joblib')
    components['variance_selector'] = feature_selectors['variance_selector']
    components['mi_feature_indices'] = feature_selectors['mi_feature_indices']
    components['selected_features'] = feature_selectors['selected_features']

    components['xgb_model'] = joblib.load(f'{model_dir}/xgb_model.joblib')

    with open(f'{model_dir}/disease_classes.json', 'r') as f:
        components['disease_classes'] = json.load(f)

    return components


def predict_disease_xgb(symptoms, components, top_k=5):
    """
    Predict disease from symptoms using XGBoost.

    Parameters:
    -----------
    symptoms : array-like, shape (1, n_original_features)
        Binary symptom vector
    components : dict
        Loaded model components
    top_k : int
        Number of top predictions to return

    Returns:
    --------
    List of (disease, probability) tuples
    """
    # Preprocess
    X = components['variance_selector'].transform(symptoms)
    X = X[:, components['mi_feature_indices']]

    # Predict with XGBoost
    probas = components['xgb_model'].predict_proba(X)[0]

    # Get top-k
    top_k_indices = np.argsort(probas)[-top_k:][::-1]
    results = [
        (components['disease_classes'][idx], float(probas[idx]))
        for idx in top_k_indices
    ]

    return results


# Example usage:
if __name__ == '__main__':
    # Load models
    components = load_xgb_predictor('saved_models')

    # Create sample symptoms (132 features, binary)
    sample_symptoms = np.zeros((1, 132))
    sample_symptoms[0, [10, 20, 30]] = 1  # Some symptoms present

    # Predict
    predictions = predict_disease_xgb(sample_symptoms, components, top_k=5)

    print("Top 5 Disease Predictions:")
    for disease, prob in predictions:
        print(f"  {disease}: {prob:.3f}")
