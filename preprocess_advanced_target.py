"""
Advanced Data Preprocessing - Optimized Version
Handles all edge cases and optimizes for your dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pickle
import sys
import warnings

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 80)
print("ADVANCED DATA PREPROCESSING (OPTIMIZED)")
print("=" * 80)

# Load data with error handling
BASE_DIR = Path.cwd()
data_file = None

search_paths = [
    BASE_DIR / "Ovarian_patient_data.csv",
    BASE_DIR.parent / "Ovarian_patient_data.csv",
]

for path in search_paths:
    if path.exists():
        data_file = path
        break

if data_file is None:
    print("\nERROR: Ovarian_patient_data.csv not found!")
    print("Searched in:")
    for path in search_paths:
        print(f"  - {path}")
    sys.exit(1)

print(f"\nLoading: {data_file}")
try:
    df = pd.read_csv(data_file)
    print(f"Initial shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
except Exception as e:
    print(f"ERROR loading CSV: {e}")
    sys.exit(1)

# Verify required columns
if 'RiskLabel' not in df.columns:
    print("ERROR: 'RiskLabel' column not found!")
    print(f"Available columns: {df.columns.tolist()}")
    sys.exit(1)

# Create binary target
df['binary_target'] = (df['RiskLabel'] > 0).astype(int)
healthy_count = (df['binary_target'] == 0).sum()
cancer_count = (df['binary_target'] == 1).sum()
print(f"\nTarget distribution: Healthy={healthy_count:,} ({healthy_count/len(df)*100:.1f}%), "
      f"Cancer={cancer_count:,} ({cancer_count/len(df)*100:.1f}%)")

# ============================================================================
# STEP 1: REMOVE DUPLICATES
# ============================================================================
print("\n" + "-" * 80)
print("STEP 1: Remove Duplicates")
print("-" * 80)

initial_rows = len(df)
df = df.drop_duplicates()
duplicates_removed = initial_rows - len(df)

if duplicates_removed > 0:
    print(f"Removed: {duplicates_removed:,} duplicate rows ({duplicates_removed/initial_rows*100:.2f}%)")
else:
    print("No duplicates found")
print(f"Remaining: {len(df):,} rows")

# ============================================================================
# STEP 2: HANDLE MISSING VALUES
# ============================================================================
print("\n" + "-" * 80)
print("STEP 2: Handle Missing Values")
print("-" * 80)

missing = df.isnull().sum()
missing_cols = missing[missing > 0]

if len(missing_cols) > 0:
    print(f"\nFound {len(missing_cols)} columns with missing values")

    # Drop columns with >50% missing
    high_missing_pct = (missing / len(df)) > 0.5
    cols_to_drop = high_missing_pct[high_missing_pct].index.tolist()

    if cols_to_drop:
        print(f"Dropping {len(cols_to_drop)} columns with >50% missing:")
        for col in cols_to_drop:
            print(f"  - {col}: {missing[col]:,} missing ({missing[col]/len(df)*100:.1f}%)")
        df = df.drop(columns=cols_to_drop)

    # Impute remaining missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_numeric = [col for col in numeric_cols if df[col].isnull().sum() > 0]

    if missing_numeric:
        print(f"\nImputing {len(missing_numeric)} numeric columns with median...")
        imputer = SimpleImputer(strategy='median')
        df[missing_numeric] = imputer.fit_transform(df[missing_numeric])
        print(f"[DONE] Imputed: {', '.join(missing_numeric[:3])}{'...' if len(missing_numeric) > 3 else ''}")
else:
    print("No missing values found")

# ============================================================================
# STEP 3: HANDLE OUTLIERS (IQR Method)
# ============================================================================
print("\n" + "-" * 80)
print("STEP 3: Handle Outliers (IQR Capping)")
print("-" * 80)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
exclude_cols = ['RiskLabel', 'binary_target']
features = [col for col in numeric_cols if col not in exclude_cols]

outliers_handled = 0
outlier_features = []

for col in features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    # Skip if IQR is too small (constant or near-constant feature)
    if IQR < 1e-10:
        continue

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers_low = (df[col] < lower_bound).sum()
    outliers_high = (df[col] > upper_bound).sum()

    if outliers_low + outliers_high > 0:
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        outliers_handled += outliers_low + outliers_high
        outlier_features.append(col)

print(f"Capped {outliers_handled:,} outliers in {len(outlier_features)} features")
if outlier_features:
    print(f"Features with outliers: {', '.join(outlier_features[:5])}{'...' if len(outlier_features) > 5 else ''}")

# ============================================================================
# STEP 4: REMOVE LOW-VARIANCE FEATURES
# ============================================================================
print("\n" + "-" * 80)
print("STEP 4: Remove Low-Variance Features")
print("-" * 80)

# Calculate variance (avoid division by zero)
variances = df[features].var()
low_variance = variances[variances < 0.01]

if len(low_variance) > 0:
    print(f"Removing {len(low_variance)} features with variance < 0.01:")
    print(f"  {', '.join(low_variance.index.tolist()[:5])}{'...' if len(low_variance) > 5 else ''}")
    features = [f for f in features if f not in low_variance.index]
else:
    print("No low-variance features found")

# ============================================================================
# STEP 5: REMOVE HIGHLY CORRELATED FEATURES (Optional)
# ============================================================================
print("\n" + "-" * 80)
print("STEP 5: Check Feature Correlations")
print("-" * 80)

# Check correlation with target
correlations = df[features].corrwith(df['binary_target']).abs()
low_corr = correlations[correlations < 0.01]

if len(low_corr) > 0:
    print(f"WARNING: {len(low_corr)} features have very low correlation (<0.01) with target")
    print(f"Features: {', '.join(low_corr.index.tolist()[:3])}{'...' if len(low_corr) > 3 else ''}")
    # Optionally remove them (commented out to keep all features)
    # features = [f for f in features if f not in low_corr.index]
else:
    print("All features have reasonable correlation with target")

print(f"\nFinal feature count: {len(features)}")

# ============================================================================
# STEP 6: TRAIN/VAL/TEST SPLIT (Stratified)
# ============================================================================
print("\n" + "-" * 80)
print("STEP 6: Train/Val/Test Split (Stratified)")
print("-" * 80)

X = df[features].values
y = df['binary_target'].values

# Verify we have enough samples
if len(X) < 100:
    print("ERROR: Too few samples for splitting!")
    sys.exit(1)

# 75% train, 10% val, 15% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.1176, random_state=42, stratify=y_train_val
)

print(f"Train: {X_train.shape[0]:,} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Val:   {X_val.shape[0]:,} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"Test:  {X_test.shape[0]:,} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# Verify class balance
print(f"\nClass balance:")
print(f"  Train: Healthy={np.sum(y_train==0):,}, Cancer={np.sum(y_train==1):,}")
print(f"  Val:   Healthy={np.sum(y_val==0):,}, Cancer={np.sum(y_val==1):,}")
print(f"  Test:  Healthy={np.sum(y_test==0):,}, Cancer={np.sum(y_test==1):,}")

# ============================================================================
# STEP 7: FEATURE SCALING (Standardization)
# ============================================================================
print("\n" + "-" * 80)
print("STEP 7: Feature Scaling (Z-score normalization)")
print("-" * 80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"Scaled all features: mean=0, std=1")
print(f"Example - Train mean: {X_train_scaled.mean():.6f}, std: {X_train_scaled.std():.6f}")

# ============================================================================
# STEP 8: SAVE PROCESSED DATA
# ============================================================================
print("\n" + "-" * 80)
print("STEP 8: Save Processed Data")
print("-" * 80)

output_dir = BASE_DIR / "processed_data"
output_dir.mkdir(exist_ok=True)

# Save raw (for XGBoost)
np.save(output_dir / "X_train_raw.npy", X_train)
np.save(output_dir / "X_val_raw.npy", X_val)
np.save(output_dir / "X_test_raw.npy", X_test)

# Save scaled (for Neural Network)
np.save(output_dir / "X_train_scaled.npy", X_train_scaled)
np.save(output_dir / "X_val_scaled.npy", X_val_scaled)
np.save(output_dir / "X_test_scaled.npy", X_test_scaled)

# Save labels
np.save(output_dir / "y_train.npy", y_train)
np.save(output_dir / "y_val.npy", y_val)
np.save(output_dir / "y_test.npy", y_test)

# Save scaler
with open(output_dir / "scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)

# Save feature names
with open(output_dir / "feature_names.pkl", 'wb') as f:
    pickle.dump(features, f)

# Save comprehensive metadata
metadata = {
    'features': features,
    'n_features': len(features),
    'train_size': len(X_train),
    'val_size': len(X_val),
    'test_size': len(X_test),
    'duplicates_removed': duplicates_removed,
    'outliers_capped': outliers_handled,
    'initial_rows': initial_rows,
    'final_rows': len(df),
    'class_balance_train': {'healthy': np.sum(y_train==0), 'cancer': np.sum(y_train==1)},
    'class_balance_test': {'healthy': np.sum(y_test==0), 'cancer': np.sum(y_test==1)}
}

with open(output_dir / "metadata.pkl", 'wb') as f:
    pickle.dump(metadata, f)

print(f"\nSaved to: {output_dir}/")
print("Files created:")
print("  - X_train/val/test_raw.npy (for XGBoost)")
print("  - X_train/val/test_scaled.npy (for Neural Network)")
print("  - y_train/val/test.npy (labels)")
print("  - scaler.pkl (StandardScaler)")
print("  - feature_names.pkl (feature list)")
print("  - metadata.pkl (preprocessing info)")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("PREPROCESSING COMPLETE")
print("=" * 80)

print(f"\nSummary:")
print(f"  Initial rows:        {initial_rows:,}")
print(f"  Duplicates removed:  {duplicates_removed:,}")
print(f"  Outliers capped:     {outliers_handled:,}")
print(f"  Final rows:          {len(df):,}")
print(f"  Final features:      {len(features)}")
print(f"  ")
print(f"  Train samples:       {len(X_train):,} (75%)")
print(f"  Val samples:         {len(X_val):,} (10%)")
print(f"  Test samples:        {len(X_test):,} (15%)")

print("\nData quality:")
print(f"  Missing values:      Handled")
print(f"  Duplicates:          Removed")
print(f"  Outliers:            Capped (IQR method)")
print(f"  Low-variance:        Removed")
print(f"  Scaling:             Standardized")

print("\n[SUCCESS] Ready for model training!")
print("=" * 80)