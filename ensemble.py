"""
Ensemble Model - Windows Compatible
"""

import numpy as np
import pickle
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import sys

# UTF-8 encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 70)
print("ENSEMBLE MODEL")
print("=" * 70)

BASE_DIR = Path.cwd()
RESULTS_DIR = BASE_DIR / "results"

# Load predictions
print("\nLoading model predictions...")

with open(RESULTS_DIR / "xgboost_predictions.pkl", 'rb') as f:
    xgb_pred = pickle.load(f)

with open(RESULTS_DIR / "tabular_nn_predictions.pkl", 'rb') as f:
    nn_pred = pickle.load(f)

y_test = np.array(xgb_pred['y_true'])
xgb_proba = np.array(xgb_pred['y_proba'])
nn_proba = np.array(nn_pred['y_proba'])

print(f"Test samples: {len(y_test):,}")

# Load individual metrics
with open(RESULTS_DIR / "xgboost_metrics.json", 'r') as f:
    xgb_metrics = json.load(f)

with open(RESULTS_DIR / "tabular_nn_metrics.json", 'r') as f:
    nn_metrics = json.load(f)

print(f"\nIndividual models:")
print(f"  XGBoost: Acc={xgb_metrics['accuracy']*100:.2f}%, AUC={xgb_metrics['auc_roc']:.4f}")
print(f"  Tabular NN: Acc={nn_metrics['accuracy']*100:.2f}%, AUC={nn_metrics['auc_roc']:.4f}")

# Ensemble (weighted average)
w1 = xgb_metrics['auc_roc']
w2 = nn_metrics['auc_roc']
total = w1 + w2

ensemble_proba = (w1 * xgb_proba + w2 * nn_proba) / total
ensemble_pred = (ensemble_proba > 0.5).astype(int)

print(f"\nEnsemble weights: XGB={w1/total:.2f}, NN={w2/total:.2f}")

# Metrics
accuracy = accuracy_score(y_test, ensemble_pred)
auc_roc = roc_auc_score(y_test, ensemble_proba)
cm = confusion_matrix(y_test, ensemble_pred)
report = classification_report(y_test, ensemble_pred, output_dict=True)

print(f"\n[RESULTS] Ensemble Accuracy: {accuracy*100:.2f}%")
print(f"[RESULTS] Ensemble AUC-ROC: {auc_roc:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TN={cm[0,0]:,}  FP={cm[0,1]:,}")
print(f"  FN={cm[1,0]:,}  TP={cm[1,1]:,}")

# Improvement
best_individual = max(xgb_metrics['accuracy'], nn_metrics['accuracy'])
improvement = (accuracy - best_individual) * 100

if improvement > 0:
    print(f"\n[IMPROVEMENT] +{improvement:.2f}% over best individual model")
else:
    print(f"\n[IMPROVEMENT] {improvement:.2f}% (ensemble slightly worse)")

# Save
metrics = {
    'model': 'Ensemble',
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

metrics_file = RESULTS_DIR / "ensemble_metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

predictions = {
    'y_true': y_test.tolist(),
    'y_pred': ensemble_pred.tolist(),
    'y_proba': ensemble_proba.tolist()
}

pred_file = RESULTS_DIR / "ensemble_predictions.pkl"
with open(pred_file, 'wb') as f:
    pickle.dump(predictions, f)

print(f"\n[SAVED] Metrics: {metrics_file}")
print(f"[SAVED] Predictions: {pred_file}")

print("\n" + "=" * 70)
print("ENSEMBLE COMPLETE")
print("=" * 70)