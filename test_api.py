"""
Test the Disease Prediction API with sample cases
"""

import requests
import json

API_URL = "http://localhost:8000/api"

def test_prediction(symptoms, case_name):
    """Test a prediction with given symptoms"""
    print(f"\n{'='*70}")
    print(f"🧪 TEST CASE: {case_name}")
    print(f"{'='*70}")
    print(f"\n📋 Symptoms ({len(symptoms)}):")
    for i, symptom in enumerate(symptoms, 1):
        print(f"   {i}. {symptom}")
    
    # Make prediction request
    response = requests.post(
        f"{API_URL}/predict",
        json={"symptoms": symptoms}
    )
    
    if response.status_code == 200:
        data = response.json()
        
        if data['success']:
            print(f"\n🏥 TOP 5 PREDICTIONS:")
            print(f"{'─'*70}")
            
            for i, pred in enumerate(data['predictions'], 1):
                disease = pred['disease']
                confidence = pred['confidence']
                prob_bar = '█' * int(float(pred['probability']) * 50)
                
                print(f"  {i}. {disease[:40]:40} | {prob_bar} {confidence}")
            
            print(f"{'─'*70}")
            print(f"✅ Top prediction: {data['predictions'][0]['disease']} ({data['predictions'][0]['confidence']})")
        else:
            print(f"❌ Error: {data.get('error', 'Unknown error')}")
    else:
        print(f"❌ HTTP Error {response.status_code}: {response.text}")


def main():
    print("\n" + "="*70)
    print("🚀 DISEASE PREDICTION API - SAMPLE TEST CASES")
    print("="*70)
    
    # Test Case 1: Fungal Infection
    test_prediction(
        symptoms=[
            "itching",
            "skin_rash",
            "nodal_skin_eruptions",
            "dischromic _patches"
        ],
        case_name="Fungal Infection Symptoms"
    )
    
    # Test Case 2: Diabetes
    test_prediction(
        symptoms=[
            "fatigue",
            "weight_loss",
            "restlessness",
            "lethargy",
            "irregular_sugar_level",
            "blurred_and_distorted_vision",
            "obesity",
            "excessive_hunger",
            "polyuria"
        ],
        case_name="Diabetes Symptoms"
    )
    
    # Test Case 3: Common Cold
    test_prediction(
        symptoms=[
            "continuous_sneezing",
            "chills",
            "fatigue",
            "cough",
            "high_fever",
            "headache",
            "malaise",
            "phlegm",
            "throat_irritation",
            "runny_nose",
            "congestion"
        ],
        case_name="Common Cold Symptoms"
    )
    
    # Test Case 4: Heart Attack
    test_prediction(
        symptoms=[
            "chest_pain",
            "breathlessness",
            "sweating",
            "vomiting"
        ],
        case_name="Heart Attack Warning Signs"
    )
    
    # Test Case 5: Acne
    test_prediction(
        symptoms=[
            "skin_rash",
            "pus_filled_pimples",
            "blackheads",
            "scurring"
        ],
        case_name="Acne Symptoms"
    )
    
    print("\n" + "="*70)
    print("✅ ALL TEST CASES COMPLETED")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to API server!")
        print("   Please make sure the server is running at http://localhost:8000")
        print("   Run: python api_server.py")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
