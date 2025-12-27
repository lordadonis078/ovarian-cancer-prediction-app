"""
XGBoost Training - Windows Compatible
"""

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from pathlib import Path
import pickle
import json
import sys

# UTF-8 encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 70)
print("XGBOOST TRAINING")
print("=" * 70)

BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "processed_data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Load data
print("\nLoading preprocessed data...")
X_train = np.load(DATA_DIR / "X_train_raw.npy")
X_val = np.load(DATA_DIR / "X_val_raw.npy")
X_test = np.load(DATA_DIR / "X_test_raw.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print(f"Train: {X_train.shape}")
print(f"Val: {X_val.shape}")
print(f"Test: {X_test.shape}")

# Calculate scale_pos_weight
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count

print(f"\nClass balance: Negative={neg_count:,}, Positive={pos_count:,}")
print(f"Scale pos weight: {scale_pos_weight:.2f}")

# XGBoost parameters
params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 500,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': scale_pos_weight,
    'random_state': 42,
    'tree_method': 'hist',
    'early_stopping_rounds': 50
}

print("\n[TRAINING] XGBoost model...")
print(f"Parameters: max_depth={params['max_depth']}, n_estimators={params['n_estimators']}")

# Create DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test, label=y_test)

# Train
evals = [(dtrain, 'train'), (dval, 'val')]
model = xgb.train(
    params,
    dtrain,
    num_boost_round=params['n_estimators'],
    evals=evals,
    early_stopping_rounds=params['early_stopping_rounds'],
    verbose_eval=50
)

# Predict
print("\n[EVALUATING] Model on test set...")
y_proba = model.predict(dtest)
y_pred = (y_proba > 0.5).astype(int)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
auc_roc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

print(f"\n[RESULTS] Test Accuracy: {accuracy*100:.2f}%")
print(f"[RESULTS] AUC-ROC: {auc_roc:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TN={cm[0,0]:,}  FP={cm[0,1]:,}")
print(f"  FN={cm[1,0]:,}  TP={cm[1,1]:,}")

# Save model
model_file = MODELS_DIR / "xgboost_model.pkl"
with open(model_file, 'wb') as f:
    pickle.dump(model, f)
print(f"\n[SAVED] Model: {model_file}")

# Save metrics
metrics = {
    'model': 'XGBoost',
    'accuracy': float(accuracy),
    'auc_roc': float(auc_roc),
    'precision_healthy': report['0']['precision'],
    'recall_healthy': report['0']['recall'],
    'f1_healthy': report['0']['f1-score'],
    'precision_cancer': report['1']['precision'],
    'recall_cancer': report['1']['recall'],
    'f1_cancer': report['1']['f1-score'],
    'confusion_matrix': cm.tolist()
}

metrics_file = RESULTS_DIR / "xgboost_metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

# Save predictions
predictions = {
    'y_true': y_test.tolist(),
    'y_pred': y_pred.tolist(),
    'y_proba': y_proba.tolist()
}

pred_file = RESULTS_DIR / "xgboost_predictions.pkl"
with open(pred_file, 'wb') as f:
    pickle.dump(predictions, f)

print(f"[SAVED] Metrics: {metrics_file}")
print(f"[SAVED] Predictions: {pred_file}")

print("\n" + "=" * 70)
print("XGBOOST TRAINING COMPLETE")
print("=" * 70)