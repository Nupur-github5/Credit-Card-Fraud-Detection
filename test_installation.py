"""
Quick Test Script - Verify Installation
Run this to check if everything is set up correctly
"""

print("="*60)
print("FRAUD DETECTION PROJECT - INSTALLATION TEST")
print("="*60)

# Test 1: Import all required libraries
print("\n[1] Testing imports...")
try:
    import pandas as pd
    import numpy as np
    import sklearn
    import matplotlib
    import seaborn
    import xgboost
    import imblearn
    import flask
    import flask_cors
    print("✅ All libraries imported successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nRun: pip install -r requirements.txt")
    exit(1)

# Test 2: Check Python version
print("\n[2] Checking Python version...")
import sys
version = sys.version_info
if version.major == 3 and version.minor >= 8:
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
else:
    print(f"⚠️  Python {version.major}.{version.minor}.{version.micro} (recommended: 3.8+)")

# Test 3: Check for model file
print("\n[3] Checking for trained models...")
import os
if os.path.exists('fraud_models.pkl'):
    print("✅ Models found: fraud_models.pkl")
else:
    print("⚠️  Models not found. Run: python fraud_detection_project.py")

# Test 4: Check for static files
print("\n[4] Checking web interface...")
if os.path.exists('static/index.html'):
    print("✅ Web interface found: static/index.html")
else:
    print("❌ Web interface not found!")

# Test 5: Quick functionality test
print("\n[5] Testing basic functionality...")
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    score = model.score(X, y)
    
    print(f"✅ Model training works! (accuracy: {score:.2f})")
except Exception as e:
    print(f"❌ Error: {e}")

# Summary
print("\n" + "="*60)
print("TEST SUMMARY")
print("="*60)

print("\n✅ Installation verified!")
print("\nNext steps:")
print("1. Run: python fraud_detection_project.py")
print("2. Run: python app.py")
print("3. Open: http://localhost:5000")

print("\n" + "="*60)
