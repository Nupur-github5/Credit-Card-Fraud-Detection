"""
Flask Backend for Credit Card Fraud Detection Demo
Simple API server to serve predictions
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pickle
import os

app = Flask(__name__, static_folder='static')
CORS(app)

# Load models
print("Loading models...")
try:
    with open('fraud_models.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    models = model_data['models']
    scaler = model_data['scaler']
    iso_forest = model_data['iso_forest']
    feature_names = model_data['feature_names']
    config = model_data['config']
    anomaly_range = model_data['anomaly_scores_range']
    
    print(f"✓ Loaded {len(models)} models")
    print(f"✓ Features: {len(feature_names)}")
except FileNotFoundError:
    print("ERROR: Models not found. Run fraud_detection_project.py first!")
    models = None

@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('static', 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict fraud for a transaction
    
    Expected JSON:
    {
        "features": [v1, v2, ..., v28, amount, time],
        "model": "XGBoost",  # optional
        "use_hybrid": true    # optional
    }
    """
    if models is None:
        return jsonify({'error': 'Models not loaded'}), 500
    
    try:
        data = request.json
        
        # Get parameters
        features = np.array(data['features']).reshape(1, -1)
        model_name = data.get('model', 'XGBoost')
        use_hybrid = data.get('use_hybrid', True)
        
        # Validate
        if features.shape[1] != len(feature_names):
            return jsonify({
                'error': f'Expected {len(feature_names)} features, got {features.shape[1]}'
            }), 400
        
        if model_name not in models:
            return jsonify({
                'error': f'Model {model_name} not found',
                'available_models': list(models.keys())
            }), 400
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Get ML prediction
        model = models[model_name]
        ml_prob = float(model.predict_proba(features_scaled)[0, 1])
        
        if use_hybrid:
            # Get anomaly score
            anomaly_score_raw = float(iso_forest.score_samples(features_scaled)[0])
            anomaly_score = (anomaly_score_raw - anomaly_range['min']) / (anomaly_range['max'] - anomaly_range['min'])
            anomaly_score = 1 - anomaly_score
            
            # Combine
            final_prob = (
                config['hybrid_weights']['ml'] * ml_prob +
                config['hybrid_weights']['anomaly'] * anomaly_score
            )
        else:
            final_prob = ml_prob
            anomaly_score = None
        
        # Make prediction
        prediction = 'FRAUD' if final_prob > 0.5 else 'NORMAL'
        confidence = final_prob if prediction == 'FRAUD' else 1 - final_prob
        
        result = {
            'prediction': prediction,
            'fraud_probability': final_prob,
            'confidence': confidence,
            'ml_probability': ml_prob,
            'anomaly_score': anomaly_score,
            'model_used': model_name,
            'hybrid': use_hybrid,
            'threshold': 0.5
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models"""
    if models is None:
        return jsonify({'error': 'Models not loaded'}), 500
    
    return jsonify({
        'models': list(models.keys()),
        'feature_count': len(feature_names),
        'features': feature_names
    })

@app.route('/api/random-sample', methods=['GET'])
def random_sample():
    """Generate a random transaction sample"""
    # Generate random features (demo purposes)
    np.random.seed(None)
    
    # Decide if fraud or normal
    is_fraud = np.random.random() < 0.1  # 10% fraud
    
    if is_fraud:
        # Fraud-like pattern
        features = np.random.randn(28) * 2 + 1.5
        amount = float(np.random.gamma(3, 100))
    else:
        # Normal pattern
        features = np.random.randn(28) * 0.5
        amount = float(np.random.gamma(2, 50))
    
    time = float(np.random.uniform(0, 172800))
    
    all_features = np.concatenate([features, [amount, time]])
    
    return jsonify({
        'features': all_features.tolist(),
        'feature_names': feature_names,
        'is_fraud': is_fraud  # Ground truth for demo
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': models is not None
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("CREDIT CARD FRAUD DETECTION - API SERVER")
    print("="*60)
    print("\n🚀 Starting Flask server...")
    print("📍 API Endpoints:")
    print("   - POST /api/predict      - Predict fraud for transaction")
    print("   - GET  /api/models       - Get available models")
    print("   - GET  /api/random-sample - Generate random sample")
    print("   - GET  /health           - Health check")
    print("\n🌐 Frontend: http://localhost:5000")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
