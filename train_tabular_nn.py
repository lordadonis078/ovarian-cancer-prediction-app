"""
Tabular Neural Network Training - Windows Compatible
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from pathlib import Path
import pickle
import json
import sys

# UTF-8 encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 70)
print("TABULAR NEURAL NETWORK TRAINING")
print("=" * 70)

BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "processed_data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DEVICE = torch.device('cpu')
print(f"\nDevice: {DEVICE}")

# Load data
print("\nLoading preprocessed data...")
X_train = np.load(DATA_DIR / "X_train_scaled.npy")
X_val = np.load(DATA_DIR / "X_val_scaled.npy")
X_test = np.load(DATA_DIR / "X_test_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print(f"Train: {X_train.shape}")
print(f"Val: {X_val.shape}")
print(f"Test: {X_test.shape}")

# Create datasets
train_dataset = TensorDataset(
    torch.FloatTensor(X_train),
    torch.LongTensor(y_train)
)
val_dataset = TensorDataset(
    torch.FloatTensor(X_val),
    torch.LongTensor(y_val)
)
test_dataset = TensorDataset(
    torch.FloatTensor(X_test),
    torch.LongTensor(y_test)
)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

# Model
class TabularNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)

model = TabularNN(X_train.shape[1]).to(DEVICE)

# Calculate class weights
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
weight = torch.FloatTensor([1.0, neg_count / pos_count]).to(DEVICE)

print(f"\nClass weights: {weight.tolist()}")

criterion = nn.CrossEntropyLoss(weight=weight)
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# Training
NUM_EPOCHS = 50
PATIENCE = 10

print(f"\n[TRAINING] Neural Network for {NUM_EPOCHS} epochs...")

best_val_auc = 0
patience_counter = 0

for epoch in range(NUM_EPOCHS):
    # Train
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validate
    model.eval()
    val_preds = []
    val_probs = []
    val_true = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            val_probs.extend(probs.cpu().numpy())
            val_preds.extend(preds.cpu().numpy())
            val_true.extend(y_batch.numpy())

    val_acc = accuracy_score(val_true, val_preds)
    val_auc = roc_auc_score(val_true, val_probs)

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] Val Acc: {val_acc*100:.1f}%, AUC: {val_auc:.4f}")

    # Early stopping
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        patience_counter = 0
        torch.save(model.state_dict(), MODELS_DIR / "tabular_nn_model.pth")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

# Load best model
model.load_state_dict(torch.load(MODELS_DIR / "tabular_nn_model.pth"))
print(f"\n[LOADED] Best model (Val AUC: {best_val_auc:.4f})")

# Test
print("\n[EVALUATING] Model on test set...")
model.eval()
test_preds = []
test_probs = []
test_true = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(DEVICE)
        outputs = model(X_batch)
        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)

        test_probs.extend(probs.cpu().numpy())
        test_preds.extend(preds.cpu().numpy())
        test_true.extend(y_batch.numpy())

test_preds = np.array(test_preds)
test_probs = np.array(test_probs)
test_true = np.array(test_true)

# Metrics
accuracy = accuracy_score(test_true, test_preds)
auc_roc = roc_auc_score(test_true, test_probs)
cm = confusion_matrix(test_true, test_preds)
report = classification_report(test_true, test_preds, output_dict=True)

print(f"\n[RESULTS] Test Accuracy: {accuracy*100:.2f}%")
print(f"[RESULTS] AUC-ROC: {auc_roc:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TN={cm[0,0]:,}  FP={cm[0,1]:,}")
print(f"  FN={cm[1,0]:,}  TP={cm[1,1]:,}")

# Save metrics
metrics = {
    'model': 'Tabular NN',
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

metrics_file = RESULTS_DIR / "tabular_nn_metrics.json"
with open(metrics_file, 'w') as f:
    json.dump(metrics, f, indent=2)

# Save predictions
predictions = {
    'y_true': test_true.tolist(),
    'y_pred': test_preds.tolist(),
    'y_proba': test_probs.tolist()
}

pred_file = RESULTS_DIR / "tabular_nn_predictions.pkl"
with open(pred_file, 'wb') as f:
    pickle.dump(predictions, f)

print(f"\n[SAVED] Model: {MODELS_DIR / 'tabular_nn_model.pth'}")
print(f"[SAVED] Metrics: {metrics_file}")
print(f"[SAVED] Predictions: {pred_file}")

print("\n" + "=" * 70)
print("NEURAL NETWORK TRAINING COMPLETE")
print("=" * 70)