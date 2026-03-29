# 💳 Credit Card Fraud Detection - Demo Project

A simple, demo-friendly Machine Learning project for detecting credit card fraud using multiple ML models, anomaly detection, and a hybrid approach.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![ML](https://img.shields.io/badge/ML-Multiple%20Models-green)
![Demo](https://img.shields.io/badge/Demo-Ready-orange)

## 🎯 Project Overview

This project demonstrates credit card fraud detection using:
- **4 ML Models**: Logistic Regression, Random Forest, XGBoost, and Simple Graph-Inspired Neural Network
- **Anomaly Detection**: Isolation Forest
- **Hybrid Approach**: Combines ML predictions with anomaly scores
- **Interactive Web Demo**: Simple HTML/JS frontend with Flask backend

**Target Accuracy**: 50-60% (demo-friendly, not production-level)

## 📁 Project Structure

```
fraud-detection/
│
├── fraud_detection_project.py    # Main ML pipeline (training & evaluation)
├── app.py                         # Flask API server
├── static/
│   └── index.html                 # Web interface
├── requirements.txt               # Python dependencies
├── README.md                      # This file
│
└── Generated Files:
    ├── fraud_models.pkl           # Trained models (after running)
    └── fraud_detection_results.png # Visualizations (after running)
```

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Main ML Script

This will:
- Load/create dataset
- Train all models
- Generate visualizations
- Save models for the web demo

```bash
python fraud_detection_project.py
```

**Expected Output**:
- Console output showing training progress
- `fraud_models.pkl` - Trained models
- `fraud_detection_results.png` - Visualization dashboard

### Step 3: Start the Web Demo

```bash
python app.py
```

**Access the demo at**: http://localhost:5000

## 📊 Features

### 1. Multiple ML Models

- **Logistic Regression**: Simple baseline model
- **Random Forest**: Ensemble method with 100 trees
- **XGBoost**: Gradient boosting (best performance)
- **Simple GNN**: Graph-inspired neural network (MLP with attention-like features)

### 2. Anomaly Detection

- **Isolation Forest**: Identifies outliers in transaction patterns
- Generates anomaly scores for each transaction

### 3. Hybrid Approach

Combines ML predictions with anomaly detection:
```
Final Score = 0.7 × ML Probability + 0.3 × Anomaly Score
```

### 4. Comprehensive Evaluation

- Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curve & AUC Score
- Feature Importance Analysis

### 5. Web Demo Interface

- **Random Sample Generator**: Test with synthetic data
- **Model Selection**: Choose between 4 models
- **Hybrid Mode Toggle**: Enable/disable anomaly detection
- **Real-time Predictions**: Instant fraud probability
- **Session Statistics**: Track predictions over time

## 📖 Usage Guide

### Using the Web Interface

1. **Generate Sample**:
   - Click "Random Sample" for a random transaction
   - Click "Fraud-like" for a fraud-pattern sample

2. **Select Model**:
   - Choose from: XGBoost (recommended), Random Forest, Logistic Regression, or Simple GNN

3. **Configure Settings**:
   - Toggle "Use Hybrid Mode" to combine ML + Anomaly Detection

4. **Analyze**:
   - Click "Analyze Transaction"
   - View prediction, confidence, and detailed scores

### Using the Python API

```python
from fraud_detection_project import predict_transaction
import pandas as pd

# Create a sample transaction
transaction = {
    'V1': 0.5, 'V2': -1.2, 'V3': 0.8,
    # ... (V4-V27)
    'V28': 0.3,
    'Amount': 150.50,
    'Time': 84000
}

# Predict
result = predict_transaction(
    transaction,
    model_name='XGBoost',
    use_hybrid=True
)

print(f"Prediction: {result['prediction']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Using the REST API

**Endpoint**: `POST /api/predict`

**Request**:
```json
{
  "features": [0.5, -1.2, 0.8, ..., 150.50, 84000],
  "model": "XGBoost",
  "use_hybrid": true
}
```

**Response**:
```json
{
  "prediction": "FRAUD",
  "fraud_probability": 0.7234,
  "confidence": 0.7234,
  "ml_probability": 0.6845,
  "anomaly_score": 0.8213,
  "model_used": "XGBoost",
  "hybrid": true
}
```

## 📈 Dataset

### Option 1: Real Kaggle Dataset (Recommended for Production)

Download from: https://www.kaggle.com/mlg-ulb/creditcardfraud

1. Download `creditcard.csv`
2. Place in project root directory
3. Run the script - it will automatically detect and use it

### Option 2: Synthetic Demo Data (Default)

The script automatically generates synthetic data if the Kaggle dataset is not found:
- 10,000 transactions
- 0.2% fraud rate (realistic imbalance)
- PCA-transformed features (V1-V28)
- Amount and Time features

## 🎨 Visualizations

The main script generates a comprehensive dashboard including:

1. **ROC Curves**: Compare all models (ML only vs Hybrid)
2. **Model Comparison**: Bar chart of ROC-AUC scores
3. **Confusion Matrix**: Actual vs Predicted (XGBoost)
4. **Feature Importance**: Top 10 features (Random Forest)
5. **Anomaly Distribution**: Score distribution by class

Saved as: `fraud_detection_results.png`

## 🔧 Configuration

Edit `CONFIG` dictionary in `fraud_detection_project.py`:

```python
CONFIG = {
    'test_size': 0.3,              # Train-test split ratio
    'random_state': 42,            # Reproducibility seed
    'use_smote': True,             # Handle class imbalance
    'models': [...],               # Models to train
    'hybrid_weights': {            # Hybrid scoring weights
        'ml': 0.7,
        'anomaly': 0.3
    }
}
```

## 📊 Expected Performance

With synthetic data (demo mode):
- **Logistic Regression**: ROC-AUC ~0.75
- **Random Forest**: ROC-AUC ~0.80
- **XGBoost**: ROC-AUC ~0.85
- **Simple GNN**: ROC-AUC ~0.78
- **Hybrid Models**: +5-10% improvement

With real Kaggle data:
- Better performance due to real patterns
- Target accuracy: 50-60% (as requested for demo)

## 🛠️ Troubleshooting

### Models Not Loading
```bash
# Make sure to run the main script first
python fraud_detection_project.py
```

### Port Already in Use
```bash
# Change port in app.py
app.run(port=5001)  # Use different port
```

### SMOTE Memory Error
```python
# In fraud_detection_project.py, disable SMOTE
CONFIG = {
    'use_smote': False,  # Set to False
    # ...
}
```

## 🎓 Learning Outcomes

This project demonstrates:
1. **Data Preprocessing**: Scaling, train-test split, handling imbalance
2. **Multiple ML Models**: Comparison of different algorithms
3. **Ensemble Methods**: Random Forest, XGBoost
4. **Neural Networks**: Simple graph-inspired architecture
5. **Anomaly Detection**: Isolation Forest
6. **Hybrid Approaches**: Combining different techniques
7. **Model Evaluation**: ROC-AUC, confusion matrix, classification metrics
8. **Web Deployment**: Flask API + HTML/JS frontend
9. **Real-time Inference**: Loading models and making predictions

## 📝 API Documentation

### GET /api/models
Get available models and features.

**Response**:
```json
{
  "models": ["Logistic Regression", "Random Forest", "XGBoost", "Simple GNN"],
  "feature_count": 30,
  "features": ["V1", "V2", ..., "Amount", "Time"]
}
```

### GET /api/random-sample
Generate a random transaction sample.

**Response**:
```json
{
  "features": [0.123, -0.456, ...],
  "feature_names": ["V1", "V2", ...],
  "is_fraud": false
}
```

### GET /health
Health check endpoint.

**Response**:
```json
{
  "status": "healthy",
  "models_loaded": true
}
```

## 🎯 Future Enhancements

- [ ] Add more sophisticated GNN with graph structure
- [ ] Implement real-time monitoring dashboard
- [ ] Add model explainability (SHAP values)
- [ ] Support for incremental learning
- [ ] Add authentication and logging
- [ ] Deploy to cloud (AWS/GCP/Azure)

## 📜 License

This is a demo/educational project. Feel free to use and modify as needed.

## 🤝 Contributing

This is a demo project, but suggestions are welcome! Feel free to:
1. Fork the repository
2. Make improvements
3. Submit a pull request

## 📧 Contact

For questions or feedback about this demo project, please open an issue.

---

**Made with ❤️ for Machine Learning Education**

**Note**: This is a simplified demo project designed for learning and demonstration purposes. For production use, consider:
- More sophisticated feature engineering
- Advanced model tuning
- Comprehensive error handling
- Security measures
- Scalability optimizations
- Regulatory compliance (PCI DSS, etc.)
