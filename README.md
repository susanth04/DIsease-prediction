# 🏥 Disease Prediction System - Complete ML Project

## 📋 Project Overview

This is a comprehensive end-to-end machine learning project that predicts diseases based on patient symptoms using a **Stacked Ensemble Model**. The system analyzes 132 binary symptom features to predict among 41 different diseases.

### 🎯 Key Features

- **7-Part Jupyter Notebook Series**: Complete ML pipeline from EDA to deployment
- **Stacked Ensemble Model**: Combining RF, XGBoost, LightGBM, and CatBoost
- **Interactive Web Interface**: Beautiful UI for symptom selection and prediction
- **REST API Backend**: Flask server for model inference
- **SHAP Explainability**: Interpretable AI with feature importance
- **Optuna Hyperparameter Tuning**: Optimized model performance

### 📊 Dataset

- **Training Set**: 4,920 samples (ML-OPTMISIED/Training.csv)
- **Testing Set**: 42 samples (ML-OPTMISIED/Testing.csv)
- **Features**: 132 binary symptom columns
- **Target**: 41 disease classes (prognosis column)

---

## 🚀 Quick Start Guide

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run the Notebooks (In Order)

Execute the notebooks sequentially to train the models:

1. **Part 1 - EDA & Problem Statement**
   ```
   Disease_Symptom_Stacked_Model_Part1_EDA.ipynb
   ```
   - Exploratory Data Analysis
   - Visualizations (UMAP, t-SNE, correlation heatmaps)
   - Data quality checks

2. **Part 2 - Preprocessing & Feature Engineering**
   ```
   Disease_Symptom_Stacked_Model_Part2_Preprocessing.ipynb
   ```
   - Memory optimization
   - Label encoding
   - Train/Val/Test split (70/15/15)
   - Variance threshold & mutual information feature selection

3. **Part 3 - Base Models Training**
   ```
   Disease_Symptom_Stacked_Model_Part3_BaseModels.ipynb
   ```
   - Random Forest
   - XGBoost
   - LightGBM
   - CatBoost
   - Individual model evaluation

4. **Part 4 - Stacking Ensemble**
   ```
   Disease_Symptom_Stacked_Model_Part4_Stacking.ipynb
   ```
   - 5-fold Out-Of-Fold (OOF) predictions
   - Meta-learner training
   - Top-1, Top-3, Top-5 accuracy

5. **Part 5 - Hyperparameter Tuning**
   ```
   Disease_Symptom_Stacked_Model_Part5_Tuning.ipynb
   ```
   - Optuna optimization
   - Grid search for key parameters
   - Performance improvement tracking

6. **Part 6 - Evaluation & Interpretability**
   ```
   Disease_Symptom_Stacked_Model_Part6_Evaluation.ipynb
   ```
   - Confusion matrix
   - SHAP analysis
   - Feature importance
   - Error analysis

7. **Part 7 - Model Saving & Loading**
   ```
   Disease_Symptom_Stacked_Model_Part7_SaveLoad.ipynb
   ```
   - Save all models to `saved_models/` directory
   - Load and test predictions
   - Synthetic sample testing

### 3️⃣ Start the API Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

**Important**: Make sure you've run all notebooks first to generate the models in the `saved_models/` directory!

### 4️⃣ Access the Web Interface

Open your browser and navigate to:
```
http://localhost:5000
```

---

## 📁 Project Structure

```
ML_FINAL/
│
├── ML-OPTMISIED/
│   ├── Training.csv              # Training dataset
│   └── Testing.csv               # Testing dataset
│
├── frontend/
│   ├── index.html                # Main web interface
│   ├── script.js                 # JavaScript for API calls
│   └── styles.css                # Styling
│
├── saved_models/                 # Generated after running notebooks
│   ├── label_encoder.pkl
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   └── stacking_model.pkl
│
├── Disease_Symptom_Stacked_Model_Part1_EDA.ipynb
├── Disease_Symptom_Stacked_Model_Part2_Preprocessing.ipynb
├── Disease_Symptom_Stacked_Model_Part3_BaseModels.ipynb
├── Disease_Symptom_Stacked_Model_Part4_Stacking.ipynb
├── Disease_Symptom_Stacked_Model_Part5_Tuning.ipynb
├── Disease_Symptom_Stacked_Model_Part6_Evaluation.ipynb
├── Disease_Symptom_Stacked_Model_Part7_SaveLoad.ipynb
│
├── app.py                        # Flask API server
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🔌 API Endpoints

### GET `/api/symptoms`
Get list of all available symptoms (132 symptoms)

**Response:**
```json
{
  "success": true,
  "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions", ...],
  "count": 132
}
```

### GET `/api/diseases`
Get list of all diseases (41 diseases)

**Response:**
```json
{
  "success": true,
  "diseases": ["Fungal infection", "Allergy", "GERD", ...],
  "count": 41
}
```

### POST `/api/predict`
Predict disease based on symptoms

**Request:**
```json
{
  "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"],
  "model": "stacking"
}
```

**Response:**
```json
{
  "success": true,
  "prediction": {
    "primary_disease": "Fungal infection",
    "confidence": 0.95,
    "confidence_level": "Very High",
    "top_5_predictions": [
      {
        "disease": "Fungal infection",
        "probability": 0.95,
        "confidence": "95.0%"
      },
      ...
    ]
  },
  "model_used": "stacking",
  "symptoms_count": 3
}
```

### GET `/api/health`
Check API health status

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": 5,
  "diseases_count": 41,
  "symptoms_count": 132,
  "available_models": ["stacking", "random_forest", "xgboost", "lightgbm", "catboost"]
}
```

---

## 🎨 Web Interface Features

### 1. Symptom Selection
- Search through 132 symptoms
- Interactive cards with hover effects
- Real-time selected symptom tracking
- Removable symptom tags

### 2. AI-Powered Analysis
- One-click prediction
- Loading animations
- Progress indicators (3 steps)

### 3. Results Display
- Top 5 disease predictions
- Confidence scores with progress bars
- Primary, Secondary, Tertiary rankings
- Color-coded confidence levels

### 4. User Experience
- Responsive design
- Animated gradients background
- Smooth transitions
- Keyboard shortcuts (Enter to analyze, Escape to reset)

---

## 📊 Model Performance

### Expected Metrics (after training):

| Metric | Value |
|--------|-------|
| Overall Accuracy | 85%+ |
| Top-3 Accuracy | 95%+ |
| Top-5 Accuracy | 98%+ |
| Macro F1-Score | 83%+ |
| Training Time | ~10-15 min |

### Model Architecture

**Base Learners:**
- Random Forest (100 trees)
- XGBoost (gradient boosting)
- LightGBM (fast gradient boosting)
- CatBoost (categorical boosting)

**Meta-Learner:**
- Logistic Regression or LightGBM

**Stacking Strategy:**
- 5-fold Out-Of-Fold predictions
- Stratified cross-validation
- Probability calibration

---

## 🛠️ Troubleshooting

### Issue: Models not loading
**Solution**: Make sure you've run all 7 notebooks first. The models should be in `saved_models/` directory.

### Issue: API server fails to start
**Solution**: Check if port 5000 is available. You can change the port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=8080)  # Change to 8080 or another port
```

### Issue: Frontend can't connect to API
**Solution**: Update the API URL in `frontend/script.js`:
```javascript
const API_URL = 'http://localhost:8080/api';  // Match your server port
```

### Issue: Out of memory during training
**Solution**: 
- Reduce sample size in notebooks
- Use smaller models (reduce n_estimators)
- Close other applications

---

## 🔬 Technical Details

### Feature Engineering
- Binary symptom encoding (0/1)
- Variance threshold filtering (remove low-variance features)
- Mutual information ranking (top 200 features)
- Memory optimization (int8 dtype)

### Imbalance Handling
- Option A: `class_weight='balanced'`
- Option B: SMOTEENN oversampling

### Hyperparameter Tuning
- Optuna for automated search
- 50-100 trials per model
- Cross-validation scoring
- Early stopping

### Explainability
- SHAP (SHapley Additive exPlanations)
- Feature importance plots
- Individual prediction explanations
- Force plots for model transparency

---

## 📝 Citation & Credits

This project was created as a comprehensive demonstration of end-to-end machine learning workflows, including:
- Data exploration and visualization
- Feature engineering
- Model training and ensemble methods
- Hyperparameter optimization
- Model interpretation
- Web deployment

**Dataset**: Disease-Symptom dataset (41 diseases, 132 symptoms)

---

## ⚠️ Medical Disclaimer

**IMPORTANT**: This system is for **educational and demonstration purposes only**. It should **NOT** be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for medical concerns.

---

## 📧 Support

If you encounter issues:
1. Check that all notebooks have been executed in order
2. Verify the `saved_models/` directory exists and contains .pkl files
3. Ensure all dependencies are installed from `requirements.txt`
4. Check the console logs for detailed error messages

---

## 🎉 Success Checklist

- [ ] All 7 notebooks executed successfully
- [ ] Models saved to `saved_models/` directory  
- [ ] API server starts without errors
- [ ] Frontend loads at `http://localhost:5000`
- [ ] Symptoms load in the web interface
- [ ] Predictions work correctly
- [ ] Top-5 results display properly

**Congratulations! You've successfully deployed an end-to-end ML system!** 🚀

---

## 📈 Next Steps

Want to improve the system? Try:

1. **Add More Data**: Expand the dataset with more samples
2. **Feature Engineering**: Create interaction features between symptoms
3. **Deep Learning**: Try neural networks (MLP, CNN)
4. **Real-time Learning**: Implement online learning
5. **Mobile App**: Create React Native or Flutter app
6. **Docker Deployment**: Containerize for easy deployment
7. **Cloud Hosting**: Deploy to AWS, Azure, or GCP
8. **A/B Testing**: Test different model combinations

---

**Happy Predicting! 🏥💊🔬**
