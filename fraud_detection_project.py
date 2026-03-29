"""
Credit Card Fraud Detection - Complete Demo Project
A simple, demo-friendly implementation with multiple ML models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("CREDIT CARD FRAUD DETECTION - DEMO PROJECT")
print("=" * 60)

# ============================================================================
# STEP 1: SETUP & CONFIGURATION
# ============================================================================
print("\n[STEP 1] Setting up configuration...")

CONFIG = {
    'test_size': 0.3,
    'random_state': 42,
    'use_smote': True,
    'models': ['Logistic Regression', 'Random Forest', 'XGBoost', 'Simple GNN'],
    'hybrid_weights': {'ml': 0.7, 'anomaly': 0.3}
}

print(f"✓ Configuration loaded: {len(CONFIG['models'])} models to train")

# ============================================================================
# STEP 2: LOAD DATASET
# ============================================================================
print("\n[STEP 2] Loading dataset...")
print("NOTE: Download creditcard.csv from Kaggle:")
print("https://www.kaggle.com/mlg-ulb/creditcardfraud")

# For demo purposes, let's create synthetic data similar to the Kaggle dataset
# In real usage, replace this with: df = pd.read_csv('creditcard.csv')

def create_demo_dataset(n_samples=10000, fraud_ratio=0.002):
    """Create synthetic fraud detection dataset for demo"""
    np.random.seed(42)
    
    # Normal transactions
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    # Features (V1-V28 are PCA components, Amount is transaction amount)
    normal_data = np.random.randn(n_normal, 28) * 0.5
    fraud_data = np.random.randn(n_fraud, 28) * 2 + 1.5  # Different distribution
    
    # Amount feature
    normal_amounts = np.random.gamma(2, 50, n_normal)
    fraud_amounts = np.random.gamma(3, 100, n_fraud)
    
    # Time feature (seconds)
    normal_time = np.random.uniform(0, 172800, n_normal)
    fraud_time = np.random.uniform(0, 172800, n_fraud)
    
    # Combine
    features = np.vstack([normal_data, fraud_data])
    amounts = np.concatenate([normal_amounts, fraud_amounts])
    times = np.concatenate([normal_time, fraud_time])
    labels = np.concatenate([np.zeros(n_normal), np.ones(n_fraud)])
    
    # Create DataFrame
    columns = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Time']
    df = pd.DataFrame(
        np.column_stack([features, amounts, times]),
        columns=columns
    )
    df['Class'] = labels
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

# Load or create dataset
try:
    df = pd.read_csv('creditcard.csv')
    print("✓ Loaded real Kaggle dataset")
except FileNotFoundError:
    print("⚠ Kaggle dataset not found, creating synthetic demo data...")
    df = create_demo_dataset(n_samples=10000, fraud_ratio=0.002)
    print("✓ Synthetic dataset created")

print(f"\nDataset shape: {df.shape}")
print(f"Features: {df.shape[1] - 1}")
print(f"\nFirst few rows:")
print(df.head(3))

# Show class distribution
fraud_count = df['Class'].sum()
normal_count = len(df) - fraud_count
fraud_percentage = (fraud_count / len(df)) * 100

print(f"\n{'='*60}")
print("CLASS DISTRIBUTION (Imbalance Analysis)")
print(f"{'='*60}")
print(f"Normal transactions: {normal_count:,} ({100-fraud_percentage:.2f}%)")
print(f"Fraud transactions:  {fraud_count:,} ({fraud_percentage:.2f}%)")
print(f"Imbalance ratio:     1:{int(normal_count/fraud_count)}")

# ============================================================================
# STEP 3: PREPROCESSING
# ============================================================================
print(f"\n[STEP 3] Preprocessing data...")

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG['test_size'], random_state=CONFIG['random_state'], stratify=y
)

print(f"✓ Train-test split: {len(X_train)} train, {len(X_test)} test samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Features scaled using StandardScaler")

# Handle imbalance with SMOTE
if CONFIG['use_smote']:
    smote = SMOTE(random_state=CONFIG['random_state'])
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    print(f"✓ SMOTE applied: {len(X_train_balanced)} balanced samples")
    print(f"  - Normal: {(y_train_balanced == 0).sum()}")
    print(f"  - Fraud:  {(y_train_balanced == 1).sum()}")
else:
    X_train_balanced = X_train_scaled
    y_train_balanced = y_train

# ============================================================================
# STEP 4: TRAIN MODELS
# ============================================================================
print(f"\n[STEP 4] Training {len(CONFIG['models'])} models...")

models = {}
predictions = {}

# Model 1: Logistic Regression
print("\n📊 Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=CONFIG['random_state'])
lr_model.fit(X_train_balanced, y_train_balanced)
predictions['Logistic Regression'] = lr_model.predict_proba(X_test_scaled)[:, 1]
models['Logistic Regression'] = lr_model
print("✓ Logistic Regression trained")

# Model 2: Random Forest
print("\n🌲 Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=CONFIG['random_state'],
    n_jobs=-1
)
rf_model.fit(X_train_balanced, y_train_balanced)
predictions['Random Forest'] = rf_model.predict_proba(X_test_scaled)[:, 1]
models['Random Forest'] = rf_model
print("✓ Random Forest trained")

# Model 3: XGBoost
print("\n🚀 Training XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=CONFIG['random_state'],
    eval_metric='logloss'
)
xgb_model.fit(X_train_balanced, y_train_balanced)
predictions['XGBoost'] = xgb_model.predict_proba(X_test_scaled)[:, 1]
models['XGBoost'] = xgb_model
print("✓ XGBoost trained")

# Model 4: Simple Graph-Inspired Neural Network (Lightweight GNN)
print("\n🧠 Training Simple Graph-Inspired NN...")

from sklearn.neural_network import MLPClassifier

# This is a simplified "graph-inspired" approach
# In a real GNN, we'd build a graph structure, but for demo we use MLP with attention-like features
gnn_model = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),
    activation='relu',
    max_iter=200,
    random_state=CONFIG['random_state'],
    early_stopping=True,
    validation_fraction=0.1
)
gnn_model.fit(X_train_balanced, y_train_balanced)
predictions['Simple GNN'] = gnn_model.predict_proba(X_test_scaled)[:, 1]
models['Simple GNN'] = gnn_model
print("✓ Simple GNN (MLP) trained")

print("\n✅ All models trained successfully!")

# ============================================================================
# STEP 5: EVALUATION
# ============================================================================
print(f"\n[STEP 5] Evaluating models...")

results = {}

for model_name, y_pred_proba in predictions.items():
    print(f"\n{'='*60}")
    print(f"MODEL: {model_name}")
    print(f"{'='*60}")
    
    # Convert probabilities to binary predictions
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"              Predicted")
    print(f"              Normal  Fraud")
    print(f"Actual Normal  {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"       Fraud   {cm[1,0]:5d}  {cm[1,1]:5d}")
    
    # ROC-AUC Score
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Store results
    results[model_name] = {
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'confusion_matrix': cm,
        'roc_auc': roc_auc
    }

# ============================================================================
# STEP 6: ANOMALY DETECTION
# ============================================================================
print(f"\n[STEP 6] Training Isolation Forest for Anomaly Detection...")

iso_forest = IsolationForest(
    contamination=fraud_percentage/100,
    random_state=CONFIG['random_state'],
    n_jobs=-1
)
iso_forest.fit(X_train_scaled)

# Get anomaly scores (lower = more abnormal)
anomaly_scores_raw = iso_forest.score_samples(X_test_scaled)

# Normalize to 0-1 range (1 = more likely fraud)
anomaly_scores = (anomaly_scores_raw - anomaly_scores_raw.min()) / (anomaly_scores_raw.max() - anomaly_scores_raw.min())
anomaly_scores = 1 - anomaly_scores  # Invert so higher = more anomalous

print(f"✓ Isolation Forest trained")
print(f"Anomaly score range: [{anomaly_scores.min():.4f}, {anomaly_scores.max():.4f}]")

# ============================================================================
# STEP 7: HYBRID APPROACH
# ============================================================================
print(f"\n[STEP 7] Creating Hybrid Model (ML + Anomaly Detection)...")

hybrid_predictions = {}

for model_name, result in results.items():
    ml_score = result['probabilities']
    
    # Combine ML prediction with anomaly score
    hybrid_score = (
        CONFIG['hybrid_weights']['ml'] * ml_score +
        CONFIG['hybrid_weights']['anomaly'] * anomaly_scores
    )
    
    hybrid_pred = (hybrid_score > 0.5).astype(int)
    hybrid_roc_auc = roc_auc_score(y_test, hybrid_score)
    
    hybrid_predictions[model_name] = {
        'score': hybrid_score,
        'prediction': hybrid_pred,
        'roc_auc': hybrid_roc_auc
    }
    
    print(f"✓ {model_name} + Anomaly: ROC-AUC = {hybrid_roc_auc:.4f}")

# ============================================================================
# STEP 8: VISUALIZATION
# ============================================================================
print(f"\n[STEP 8] Creating visualizations...")

# Create figure with subplots
fig = plt.figure(figsize=(16, 12))

# 1. ROC Curves for all models
plt.subplot(2, 3, 1)
for model_name, result in results.items():
    fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={result['roc_auc']:.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=11)
plt.ylabel('True Positive Rate', fontsize=11)
plt.title('ROC Curves - ML Models', fontsize=13, fontweight='bold')
plt.legend(fontsize=9)
plt.grid(alpha=0.3)

# 2. ROC Curves for hybrid models
plt.subplot(2, 3, 2)
for model_name, hybrid in hybrid_predictions.items():
    fpr, tpr, _ = roc_curve(y_test, hybrid['score'])
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={hybrid['roc_auc']:.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=11)
plt.ylabel('True Positive Rate', fontsize=11)
plt.title('ROC Curves - Hybrid Models', fontsize=13, fontweight='bold')
plt.legend(fontsize=9)
plt.grid(alpha=0.3)

# 3. Model Comparison (ROC-AUC)
plt.subplot(2, 3, 3)
model_names = list(results.keys())
ml_aucs = [results[m]['roc_auc'] for m in model_names]
hybrid_aucs = [hybrid_predictions[m]['roc_auc'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35

plt.bar(x - width/2, ml_aucs, width, label='ML Only', alpha=0.8)
plt.bar(x + width/2, hybrid_aucs, width, label='Hybrid', alpha=0.8)

plt.xlabel('Model', fontsize=11)
plt.ylabel('ROC-AUC Score', fontsize=11)
plt.title('Model Performance Comparison', fontsize=13, fontweight='bold')
plt.xticks(x, [m.replace(' ', '\n') for m in model_names], fontsize=9)
plt.legend(fontsize=10)
plt.ylim(0.5, 1.0)
plt.grid(axis='y', alpha=0.3)

# 4. Confusion Matrix - Best Model (XGBoost)
plt.subplot(2, 3, 4)
cm = results['XGBoost']['confusion_matrix']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix - XGBoost', fontsize=13, fontweight='bold')
plt.ylabel('Actual', fontsize=11)
plt.xlabel('Predicted', fontsize=11)
plt.xticks([0.5, 1.5], ['Normal', 'Fraud'])
plt.yticks([0.5, 1.5], ['Normal', 'Fraud'], rotation=0)

# 5. Feature Importance (Random Forest)
plt.subplot(2, 3, 5)
importances = rf_model.feature_importances_
indices = np.argsort(importances)[-10:]  # Top 10 features
feature_names = X.columns[indices]

plt.barh(range(len(indices)), importances[indices], alpha=0.8)
plt.yticks(range(len(indices)), feature_names, fontsize=9)
plt.xlabel('Importance', fontsize=11)
plt.title('Top 10 Feature Importance (RF)', fontsize=13, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# 6. Anomaly Score Distribution
plt.subplot(2, 3, 6)
normal_mask = y_test == 0
fraud_mask = y_test == 1

plt.hist(anomaly_scores[normal_mask], bins=50, alpha=0.6, label='Normal', density=True)
plt.hist(anomaly_scores[fraud_mask], bins=50, alpha=0.6, label='Fraud', density=True)
plt.xlabel('Anomaly Score', fontsize=11)
plt.ylabel('Density', fontsize=11)
plt.title('Anomaly Score Distribution', fontsize=13, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/fraud_detection_results.png', dpi=150, bbox_inches='tight')
print(f"✓ Visualization saved: fraud_detection_results.png")

# ============================================================================
# STEP 9: DEMO FUNCTION
# ============================================================================
print(f"\n[STEP 9] Creating demo prediction function...")

def predict_transaction(transaction_data, model_name='XGBoost', use_hybrid=True):
    """
    Predict fraud probability for a transaction
    
    Parameters:
    -----------
    transaction_data : dict or pandas Series
        Transaction features
    model_name : str
        Which model to use
    use_hybrid : bool
        Whether to use hybrid approach
    
    Returns:
    --------
    dict with prediction details
    """
    # Convert to numpy array
    if isinstance(transaction_data, dict):
        features = np.array([transaction_data[col] for col in X.columns]).reshape(1, -1)
    else:
        features = transaction_data.values.reshape(1, -1)
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Get ML prediction
    model = models[model_name]
    ml_prob = model.predict_proba(features_scaled)[0, 1]
    
    if use_hybrid:
        # Get anomaly score
        anomaly_score_raw = iso_forest.score_samples(features_scaled)[0]
        anomaly_score = (anomaly_score_raw - anomaly_scores_raw.min()) / (anomaly_scores_raw.max() - anomaly_scores_raw.min())
        anomaly_score = 1 - anomaly_score
        
        # Combine
        final_prob = (
            CONFIG['hybrid_weights']['ml'] * ml_prob +
            CONFIG['hybrid_weights']['anomaly'] * anomaly_score
        )
    else:
        final_prob = ml_prob
        anomaly_score = None
    
    # Make prediction
    prediction = 'FRAUD' if final_prob > 0.5 else 'NORMAL'
    confidence = final_prob if prediction == 'FRAUD' else 1 - final_prob
    
    result = {
        'prediction': prediction,
        'fraud_probability': float(final_prob),
        'confidence': float(confidence),
        'ml_probability': float(ml_prob),
        'anomaly_score': float(anomaly_score) if anomaly_score is not None else None,
        'model_used': model_name,
        'hybrid': use_hybrid
    }
    
    return result

# Test the demo function with sample transactions
print("\n" + "="*60)
print("DEMO PREDICTIONS")
print("="*60)

# Test with random samples from test set
for i in range(3):
    sample_idx = np.random.randint(0, len(X_test))
    sample = X_test.iloc[sample_idx]
    actual = 'FRAUD' if y_test.iloc[sample_idx] == 1 else 'NORMAL'
    
    result = predict_transaction(sample, model_name='XGBoost', use_hybrid=True)
    
    print(f"\nTransaction #{i+1}:")
    print(f"  Actual:      {actual}")
    print(f"  Predicted:   {result['prediction']}")
    print(f"  Probability: {result['fraud_probability']:.4f}")
    print(f"  Confidence:  {result['confidence']:.4f}")
    print(f"  Correct:     {'✓' if result['prediction'] == actual else '✗'}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*60)
print("PROJECT SUMMARY")
print("="*60)
print(f"\n✅ Dataset: {len(df):,} transactions")
print(f"✅ Models trained: {len(models)}")
print(f"✅ Best ML Model: XGBoost (AUC: {results['XGBoost']['roc_auc']:.4f})")
print(f"✅ Best Hybrid: XGBoost + Anomaly (AUC: {hybrid_predictions['XGBoost']['roc_auc']:.4f})")
print(f"\n✅ All visualizations saved to: fraud_detection_results.png")
print(f"✅ Demo function ready: predict_transaction()")

print("\n" + "="*60)
print("PROJECT COMPLETE!")
print("="*60)

# Save models for web demo
import pickle

model_data = {
    'models': models,
    'scaler': scaler,
    'iso_forest': iso_forest,
    'feature_names': X.columns.tolist(),
    'config': CONFIG,
    'anomaly_scores_range': {
        'min': float(anomaly_scores_raw.min()),
        'max': float(anomaly_scores_raw.max())
    }
}

with open('/home/claude/fraud_models.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\n✅ Models saved to: fraud_models.pkl")
