"""
Correlation Analysis - Fixed for Windows Console
Analyzes feature correlations with cancer risk target
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Set UTF-8 encoding for output
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 70)
print("CORRELATION ANALYSIS - Ovarian Cancer Features")
print("=" * 70)

# Auto-detect data file location
BASE_DIR = Path.cwd()
data_file = None

search_paths = [
    BASE_DIR / "Ovarian_patient_data.csv",
    BASE_DIR.parent / "Ovarian_patient_data.csv",
    Path("C:/Users/ELITEBOOK/Downloads/Ovarian_patient_data.csv")
]

for path in search_paths:
    if path.exists():
        data_file = path
        break

if data_file is None:
    print("\nERROR: Ovarian_patient_data.csv not found!")
    print("\nSearched locations:")
    for path in search_paths:
        print(f"  - {path}")
    print("\nPlease place the CSV file in one of these locations.")
    sys.exit(1)

print(f"\nLoading data from: {data_file}")

# Load data
df = pd.read_csv(data_file)
print(f"Loaded: {df.shape}")

# Create binary target (0=Healthy, 1=Cancer)
df['binary_target'] = (df['RiskLabel'] > 0).astype(int)

healthy_count = (df['binary_target'] == 0).sum()
cancer_count = (df['binary_target'] == 1).sum()

print(f"\nTarget distribution:")
print(f"  Healthy (0): {healthy_count:,}")
print(f"  Cancer (1):  {cancer_count:,}")

# Select numeric features (exclude target columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
exclude_cols = ['RiskLabel', 'binary_target']
features = [col for col in numeric_cols if col not in exclude_cols]

print(f"\nAnalyzing {len(features)} features...")

# Calculate correlations
correlations = []
for feature in features:
    corr = df[feature].corr(df['binary_target'])
    if not np.isnan(corr):
        correlations.append({
            'Feature': feature,
            'Correlation': corr,
            'Abs_Correlation': abs(corr)
        })

# Create DataFrame
corr_df = pd.DataFrame(correlations)
corr_df = corr_df.sort_values('Abs_Correlation', ascending=False).reset_index(drop=True)

# Save results
output_dir = BASE_DIR / "results"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "correlation_analysis.csv"
corr_df.to_csv(output_file, index=False)

print(f"\nSaved results to: {output_file}")

# Display results
print("\n" + "=" * 70)
print("CORRELATIONS WITH CANCER RISK")
print("=" * 70)
print(f"{'Feature':<25} {'Correlation':>12} {'Strength':>15}")
print("-" * 70)

for _, row in corr_df.head(15).iterrows():
    corr = row['Correlation']
    abs_corr = row['Abs_Correlation']

    # Use text symbols instead of emojis
    if abs_corr >= 0.3:
        strength = "[STRONG]"
    elif abs_corr >= 0.1:
        strength = "[MODERATE]"
    else:
        strength = "[WEAK]"

    print(f"{row['Feature']:<25} {corr:>12.4f} {strength:>15}")

# Summary statistics
print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)

max_corr = corr_df['Abs_Correlation'].max()
strong_features = (corr_df['Abs_Correlation'] >= 0.3).sum()
moderate_features = ((corr_df['Abs_Correlation'] >= 0.1) & (corr_df['Abs_Correlation'] < 0.3)).sum()
weak_features = (corr_df['Abs_Correlation'] < 0.1).sum()

print(f"\nMaximum correlation: {max_corr:.4f}")
print(f"Strong features (|r| >= 0.3): {strong_features}")
print(f"Moderate features (0.1 <= |r| < 0.3): {moderate_features}")
print(f"Weak features (|r| < 0.1): {weak_features}")

# Data quality assessment
print("\n" + "=" * 70)
print("DATA QUALITY ASSESSMENT")
print("=" * 70)

if max_corr >= 0.3:
    print("\n[GOOD] DATA HAS STRONG SIGNAL")
    print(f"  - Maximum correlation: {max_corr:.4f}")
    print(f"  - {strong_features} features with strong correlation")
    print("  - Expected ML accuracy: 70-85%")
    print("  - RECOMMENDATION: Proceed with model training")
elif max_corr >= 0.15:
    print("\n[MARGINAL] DATA HAS WEAK SIGNAL")
    print(f"  - Maximum correlation: {max_corr:.4f}")
    print(f"  - Only {moderate_features} features with moderate correlation")
    print("  - Expected ML accuracy: 60-70%")
    print("  - RECOMMENDATION: Results may be mediocre")
else:
    print("\n[POOR] DATA HAS NO SIGNAL")
    print(f"  - Maximum correlation: {max_corr:.4f}")
    print(f"  - {weak_features} out of {len(corr_df)} features are weak")
    print("  - Expected ML accuracy: 50-55% (random)")
    print("  - RECOMMENDATION: Don't waste time training on this data")
    print("  - Features don't correlate with cancer risk")

print("\n" + "=" * 70)
print("CORRELATION ANALYSIS COMPLETE")
print("=" * 70)