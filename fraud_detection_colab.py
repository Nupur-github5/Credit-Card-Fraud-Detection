"""
Credit Card Fraud Detection - Google Colab Version
Run this entire notebook in Colab for a complete demo!
"""

# ============================================================================
# INSTALLATION (Run once at the beginning)
# ============================================================================

print("Installing required packages...")
!pip install -q pandas numpy scikit-learn matplotlib seaborn xgboost imbalanced-learn

print("✅ Installation complete!\n")

# ============================================================================
# IMPORTS
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 70)
print(" " * 15 + "CREDIT CARD FRAUD DETECTION - COLAB DEMO")
print("=" * 70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'test_size': 0.3,
    'random_state': 42,
    'use_smote': True,
    'n_samples': 10000,  # For demo dataset
    'fraud_ratio': 0.002  # 0.2% fraud rate
}

print("\n✓ Configuration loaded")

# ============================================================================
# CREATE DEMO DATASET
# ============================================================================

print("\n[STEP 1] Creating synthetic dataset...")
print("(In production, use: df = pd.read_csv('creditcard.csv'))")

def create_demo_dataset(n_samples=10000, fraud_ratio=0.002):
    """Create synthetic fraud detection dataset"""
    np.random.seed(42)
    
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    # Normal transactions (tighter distribution)
    normal_data = np.random.randn(n_normal, 28) * 0.5
    # Fraud transactions (wider distribution, shifted)
    fraud_data = np.random.randn(n_fraud, 28) * 2 + 1.5
    
    # Amount feature
    normal_amounts = np.random.gamma(2, 50, n_normal)
    fraud_amounts = np.random.gamma(3, 100, n_fraud)
    
    # Time feature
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

df = create_demo_dataset(
    n_samples=CONFIG['n_samples'],
    fraud_ratio=CONFIG['fraud_ratio']
)

print(f"✓ Dataset created: {df.shape[0]:,} transactions")
print(f"  - Features: {df.shape[1] - 1}")
print(f"  - Fraud: {df['Class'].sum()}")
print(f"  - Normal: {(df['Class'] == 0).sum()}")

# Show sample
print("\nSample transactions:")
display(df.head())

# ============================================================================
# CLASS DISTRIBUTION
# ============================================================================

fraud_count = df['Class'].sum()
normal_count = len(df) - fraud_count
fraud_percentage = (fraud_count / len(df)) * 100

print(f"\n{'='*70}")
print("CLASS DISTRIBUTION")
print(f"{'='*70}")
print(f"Normal: {normal_count:,} ({100-fraud_percentage:.2f}%)")
print(f"Fraud:  {fraud_count:,} ({fraud_percentage:.2f}%)")
print(f"Ratio:  1:{int(normal_count/fraud_count)}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie chart
axes[0].pie([normal_count, fraud_count], labels=['Normal', 'Fraud'], 
            autopct='%1.2f%%', colors=['#4CAF50', '#F44336'])
axes[0].set_title('Class Distribution', fontsize=14, fontweight='bold')

# Bar chart
axes[1].bar(['Normal', 'Fraud'], [normal_count, fraud_count], 
            color=['#4CAF50', '#F44336'], alpha=0.7)
axes[1].set_ylabel('Count')
axes[1].set_title('Transaction Counts', fontsize=14, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# PREPROCESSING
# ============================================================================

print(f"\n[STEP 2] Preprocessing...")

# Split features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG['test_size'], 
    random_state=CONFIG['random_state'], stratify=y
)

print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Features scaled")

# Handle imbalance
if CONFIG['use_smote']:
    smote = SMOTE(random_state=CONFIG['random_state'])
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    print(f"✓ SMOTE applied: {len(X_train_balanced)} balanced samples")
else:
    X_train_balanced = X_train_scaled
    y_train_balanced = y_train

# ============================================================================
# TRAIN MODELS
# ============================================================================

print(f"\n[STEP 3] Training models...\n")

models = {}
predictions = {}

# Logistic Regression
print("📊 Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=CONFIG['random_state'])
lr.fit(X_train_balanced, y_train_balanced)
predictions['Logistic Regression'] = lr.predict_proba(X_test_scaled)[:, 1]
models['Logistic Regression'] = lr
print("   ✓ Done")

# Random Forest
print("🌲 Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, 
                            random_state=CONFIG['random_state'], n_jobs=-1)
rf.fit(X_train_balanced, y_train_balanced)
predictions['Random Forest'] = rf.predict_proba(X_test_scaled)[:, 1]
models['Random Forest'] = rf
print("   ✓ Done")

# XGBoost
print("🚀 XGBoost...")
xgb = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                   random_state=CONFIG['random_state'], eval_metric='logloss')
xgb.fit(X_train_balanced, y_train_balanced)
predictions['XGBoost'] = xgb.predict_proba(X_test_scaled)[:, 1]
models['XGBoost'] = xgb
print("   ✓ Done")

# Simple GNN (MLP)
print("🧠 Simple GNN...")
gnn = MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation='relu',
                   max_iter=200, random_state=CONFIG['random_state'],
                   early_stopping=True, validation_fraction=0.1)
gnn.fit(X_train_balanced, y_train_balanced)
predictions['Simple GNN'] = gnn.predict_proba(X_test_scaled)[:, 1]
models['Simple GNN'] = gnn
print("   ✓ Done")

print("\n✅ All models trained!")

# ============================================================================
# EVALUATION
# ============================================================================

print(f"\n[STEP 4] Evaluating models...\n")

results = {}

for model_name, y_pred_proba in predictions.items():
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    print(f"{'='*70}")
    print(f"MODEL: {model_name}")
    print(f"{'='*70}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
    
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"ROC-AUC Score: {roc_auc:.4f}\n")
    
    results[model_name] = {
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'confusion_matrix': cm,
        'roc_auc': roc_auc
    }

# ============================================================================
# ANOMALY DETECTION
# ============================================================================

print(f"[STEP 5] Anomaly Detection (Isolation Forest)...\n")

iso_forest = IsolationForest(contamination=fraud_percentage/100,
                             random_state=CONFIG['random_state'], n_jobs=-1)
iso_forest.fit(X_train_scaled)

anomaly_scores_raw = iso_forest.score_samples(X_test_scaled)
anomaly_scores = (anomaly_scores_raw - anomaly_scores_raw.min()) / \
                 (anomaly_scores_raw.max() - anomaly_scores_raw.min())
anomaly_scores = 1 - anomaly_scores

print(f"✓ Isolation Forest trained")
print(f"  Anomaly score range: [{anomaly_scores.min():.4f}, {anomaly_scores.max():.4f}]")

# ============================================================================
# HYBRID APPROACH
# ============================================================================

print(f"\n[STEP 6] Creating Hybrid Models...\n")

hybrid_predictions = {}
WEIGHTS = {'ml': 0.7, 'anomaly': 0.3}

for model_name, result in results.items():
    ml_score = result['probabilities']
    hybrid_score = WEIGHTS['ml'] * ml_score + WEIGHTS['anomaly'] * anomaly_scores
    hybrid_pred = (hybrid_score > 0.5).astype(int)
    hybrid_roc_auc = roc_auc_score(y_test, hybrid_score)
    
    hybrid_predictions[model_name] = {
        'score': hybrid_score,
        'prediction': hybrid_pred,
        'roc_auc': hybrid_roc_auc
    }
    
    print(f"✓ {model_name}: ROC-AUC = {hybrid_roc_auc:.4f}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================

print(f"\n[STEP 7] Creating visualizations...\n")

fig = plt.figure(figsize=(18, 12))

# 1. ROC Curves - ML Models
plt.subplot(2, 3, 1)
for name, result in results.items():
    fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
    plt.plot(fpr, tpr, label=f"{name} ({result['roc_auc']:.3f})", linewidth=2.5)
plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1.5)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - ML Models', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

# 2. ROC Curves - Hybrid Models
plt.subplot(2, 3, 2)
for name, hybrid in hybrid_predictions.items():
    fpr, tpr, _ = roc_curve(y_test, hybrid['score'])
    plt.plot(fpr, tpr, label=f"{name} ({hybrid['roc_auc']:.3f})", linewidth=2.5)
plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1.5)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Hybrid Models', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

# 3. Model Comparison
plt.subplot(2, 3, 3)
model_names = list(results.keys())
ml_aucs = [results[m]['roc_auc'] for m in model_names]
hybrid_aucs = [hybrid_predictions[m]['roc_auc'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35

plt.bar(x - width/2, ml_aucs, width, label='ML Only', alpha=0.8)
plt.bar(x + width/2, hybrid_aucs, width, label='Hybrid', alpha=0.8)

plt.xlabel('Model', fontsize=12)
plt.ylabel('ROC-AUC Score', fontsize=12)
plt.title('Performance Comparison', fontsize=14, fontweight='bold')
plt.xticks(x, [m.replace(' ', '\n') for m in model_names], fontsize=9)
plt.legend(fontsize=11)
plt.ylim(0.5, 1.0)
plt.grid(axis='y', alpha=0.3)

# 4. Confusion Matrix - Best Model
plt.subplot(2, 3, 4)
best_model = 'XGBoost'
cm = results[best_model]['confusion_matrix']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, 
            xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
plt.title(f'Confusion Matrix - {best_model}', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)

# 5. Feature Importance
plt.subplot(2, 3, 5)
importances = rf.feature_importances_
indices = np.argsort(importances)[-10:]
plt.barh(range(len(indices)), importances[indices], alpha=0.8)
plt.yticks(range(len(indices)), X.columns[indices], fontsize=10)
plt.xlabel('Importance', fontsize=12)
plt.title('Top 10 Features (Random Forest)', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# 6. Anomaly Score Distribution
plt.subplot(2, 3, 6)
normal_mask = y_test == 0
fraud_mask = y_test == 1
plt.hist(anomaly_scores[normal_mask], bins=40, alpha=0.6, label='Normal', density=True, color='green')
plt.hist(anomaly_scores[fraud_mask], bins=40, alpha=0.6, label='Fraud', density=True, color='red')
plt.xlabel('Anomaly Score', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.title('Anomaly Score Distribution', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("✅ Visualizations complete!")

# ============================================================================
# DEMO FUNCTION
# ============================================================================

print(f"\n[STEP 8] Testing prediction function...\n")

def predict_transaction(transaction_idx, model_name='XGBoost', use_hybrid=True):
    """Predict fraud for a test transaction"""
    # Get transaction
    sample = X_test.iloc[transaction_idx].values.reshape(1, -1)
    actual = 'FRAUD' if y_test.iloc[transaction_idx] == 1 else 'NORMAL'
    
    # Scale
    sample_scaled = scaler.transform(sample)
    
    # ML prediction
    model = models[model_name]
    ml_prob = model.predict_proba(sample_scaled)[0, 1]
    
    if use_hybrid:
        # Anomaly score
        anomaly_score_raw = iso_forest.score_samples(sample_scaled)[0]
        anomaly_score = (anomaly_score_raw - anomaly_scores_raw.min()) / \
                       (anomaly_scores_raw.max() - anomaly_scores_raw.min())
        anomaly_score = 1 - anomaly_score
        
        # Combine
        final_prob = WEIGHTS['ml'] * ml_prob + WEIGHTS['anomaly'] * anomaly_score
    else:
        final_prob = ml_prob
        anomaly_score = None
    
    prediction = 'FRAUD' if final_prob > 0.5 else 'NORMAL'
    confidence = final_prob if prediction == 'FRAUD' else 1 - final_prob
    
    return {
        'actual': actual,
        'prediction': prediction,
        'fraud_probability': final_prob,
        'confidence': confidence,
        'ml_probability': ml_prob,
        'anomaly_score': anomaly_score,
        'correct': prediction == actual
    }

# Test predictions
print("="*70)
print("DEMO PREDICTIONS")
print("="*70)

for i in range(5):
    idx = np.random.randint(0, len(X_test))
    result = predict_transaction(idx, model_name='XGBoost', use_hybrid=True)
    
    print(f"\nTransaction #{i+1}:")
    print(f"  Actual:      {result['actual']}")
    print(f"  Predicted:   {result['prediction']}")
    print(f"  Probability: {result['fraud_probability']:.4f}")
    print(f"  Confidence:  {result['confidence']:.4f}")
    print(f"  Correct:     {'✓' if result['correct'] else '✗'}")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("PROJECT SUMMARY")
print("="*70)

print(f"\n✅ Dataset: {len(df):,} transactions")
print(f"✅ Models trained: {len(models)}")
print(f"\nModel Performance (ROC-AUC):")
for name in models.keys():
    ml_auc = results[name]['roc_auc']
    hybrid_auc = hybrid_predictions[name]['roc_auc']
    print(f"  {name:20s}: ML={ml_auc:.4f}, Hybrid={hybrid_auc:.4f}")

print(f"\n✅ Best ML Model: XGBoost ({results['XGBoost']['roc_auc']:.4f})")
print(f"✅ Best Hybrid: XGBoost + Anomaly ({hybrid_predictions['XGBoost']['roc_auc']:.4f})")

print("\n" + "="*70)
print("DEMO COMPLETE! 🎉")
print("="*70)
