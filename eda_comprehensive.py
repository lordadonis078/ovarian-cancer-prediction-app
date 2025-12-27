"""
Comprehensive Exploratory Data Analysis (EDA)
- Missing values analysis
- Outlier detection and handling
- Duplicate removal
- Feature distributions
- Correlation analysis
- Statistical summaries
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
import sys

warnings.filterwarnings('ignore')

# UTF-8 encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

print("=" * 80)
print("COMPREHENSIVE EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# Auto-detect data file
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
    sys.exit(1)

print(f"\nLoading: {data_file}")
df = pd.read_csv(data_file)
print(f"Initial shape: {df.shape}")

# Create output directory
output_dir = BASE_DIR / "eda_results"
output_dir.mkdir(exist_ok=True)

# ============================================================================
# 1. BASIC INFORMATION
# ============================================================================
print("\n" + "=" * 80)
print("1. DATASET OVERVIEW")
print("=" * 80)

print(f"\nRows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\nColumn types:")
print(df.dtypes.value_counts())

print("\nFirst 5 rows:")
print(df.head())

# Save basic info
with open(output_dir / "dataset_info.txt", 'w') as f:
    f.write(f"Dataset Shape: {df.shape}\n")
    f.write(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
    f.write("Column Types:\n")
    f.write(str(df.dtypes))

# ============================================================================
# 2. MISSING VALUES ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("2. MISSING VALUES ANALYSIS")
print("=" * 80)

missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Column': missing.index,
    'Missing_Count': missing.values,
    'Missing_Percentage': missing_pct.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_df) > 0:
    print(f"\n{len(missing_df)} columns have missing values:")
    print(missing_df.to_string(index=False))

    # Save missing values report
    missing_df.to_csv(output_dir / "missing_values.csv", index=False)

    # Plot missing values
    if len(missing_df) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(missing_df['Column'], missing_df['Missing_Percentage'], color='coral', alpha=0.7)
        ax.set_xlabel('Missing Percentage (%)', fontsize=12)
        ax.set_title('Missing Values by Column', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "missing_values_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n[SAVED] Missing values plot: {output_dir / 'missing_values_plot.png'}")
else:
    print("\n[GOOD] No missing values found!")

# ============================================================================
# 3. DUPLICATE ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("3. DUPLICATE ANALYSIS")
print("=" * 80)

duplicates = df.duplicated().sum()
print(f"\nTotal duplicate rows: {duplicates:,} ({duplicates/len(df)*100:.2f}%)")

if duplicates > 0:
    print(f"[ACTION] Will remove {duplicates:,} duplicate rows in preprocessing")
else:
    print("[GOOD] No duplicates found!")

# ============================================================================
# 4. NUMERICAL FEATURES ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("4. NUMERICAL FEATURES ANALYSIS")
print("=" * 80)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nFound {len(numeric_cols)} numerical features")

# Statistical summary
stats_df = df[numeric_cols].describe().T
stats_df['IQR'] = stats_df['75%'] - stats_df['25%']
stats_df['Skewness'] = df[numeric_cols].skew()
stats_df['Kurtosis'] = df[numeric_cols].kurtosis()

print("\nStatistical Summary (Top 10 features):")
print(stats_df[['mean', 'std', 'min', 'max', 'Skewness']].head(10))

stats_df.to_csv(output_dir / "numerical_statistics.csv")
print(f"\n[SAVED] Full statistics: {output_dir / 'numerical_statistics.csv'}")

# ============================================================================
# 5. OUTLIER DETECTION
# ============================================================================
print("\n" + "=" * 80)
print("5. OUTLIER DETECTION (IQR Method)")
print("=" * 80)

outlier_summary = []

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    outlier_pct = (outliers / len(df)) * 100

    if outliers > 0:
        outlier_summary.append({
            'Feature': col,
            'Outliers': outliers,
            'Percentage': outlier_pct,
            'Lower_Bound': lower_bound,
            'Upper_Bound': upper_bound
        })

if outlier_summary:
    outlier_df = pd.DataFrame(outlier_summary).sort_values('Outliers', ascending=False)
    print(f"\n{len(outlier_df)} features have outliers:")
    print(outlier_df.head(10).to_string(index=False))

    outlier_df.to_csv(output_dir / "outliers_summary.csv", index=False)
    print(f"\n[SAVED] Outlier summary: {output_dir / 'outliers_summary.csv'}")

    # Plot outliers
    top_outliers = outlier_df.head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_outliers['Feature'], top_outliers['Percentage'], color='orange', alpha=0.7)
    ax.set_xlabel('Outlier Percentage (%)', fontsize=12)
    ax.set_title('Top 10 Features with Outliers', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "outliers_plot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Outlier plot: {output_dir / 'outliers_plot.png'}")
else:
    print("\n[GOOD] No outliers detected!")

# ============================================================================
# 6. FEATURE DISTRIBUTIONS
# ============================================================================
print("\n" + "=" * 80)
print("6. FEATURE DISTRIBUTIONS")
print("=" * 80)

print("\nGenerating distribution plots for top features...")

# Select top features for plotting (avoid too many)
plot_features = numeric_cols[:12] if len(numeric_cols) > 12 else numeric_cols

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

for i, col in enumerate(plot_features):
    if i < len(axes):
        axes[i].hist(df[col].dropna(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')
        axes[i].grid(axis='y', alpha=0.3)

# Hide unused subplots
for i in range(len(plot_features), len(axes)):
    axes[i].axis('off')

plt.tight_layout()
plt.savefig(output_dir / "feature_distributions.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] Distribution plots: {output_dir / 'feature_distributions.png'}")

# ============================================================================
# 7. BOX PLOTS FOR OUTLIER VISUALIZATION
# ============================================================================
print("\n" + "=" * 80)
print("7. BOX PLOTS (Outlier Visualization)")
print("=" * 80)

print("\nGenerating box plots...")

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

for i, col in enumerate(plot_features):
    if i < len(axes):
        axes[i].boxplot(df[col].dropna(), vert=True)
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_ylabel('Value')
        axes[i].grid(axis='y', alpha=0.3)

for i in range(len(plot_features), len(axes)):
    axes[i].axis('off')

plt.tight_layout()
plt.savefig(output_dir / "boxplots.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] Box plots: {output_dir / 'boxplots.png'}")

# ============================================================================
# 8. CORRELATION MATRIX
# ============================================================================
print("\n" + "=" * 80)
print("8. CORRELATION ANALYSIS")
print("=" * 80)

print("\nGenerating correlation heatmap...")

# Select top correlated features with target
if 'RiskLabel' in df.columns:
    df['binary_target'] = (df['RiskLabel'] > 0).astype(int)
    target_col = 'binary_target'
elif 'binary_target' in df.columns:
    target_col = 'binary_target'
else:
    target_col = None

if target_col:
    correlations = df[numeric_cols].corrwith(df[target_col]).abs().sort_values(ascending=False)
    top_features = correlations.head(15).index.tolist()

    if target_col not in top_features:
        top_features.append(target_col)

    corr_matrix = df[top_features].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
               center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Matrix (Top 15 Features)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Correlation heatmap: {output_dir / 'correlation_heatmap.png'}")

    # Save correlation values
    correlations.to_csv(output_dir / "target_correlations.csv", header=['Correlation'])
    print(f"[SAVED] Target correlations: {output_dir / 'target_correlations.csv'}")

# ============================================================================
# 9. TARGET VARIABLE ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("9. TARGET VARIABLE ANALYSIS")
print("=" * 80)

if 'RiskLabel' in df.columns:
    print("\nRiskLabel distribution:")
    risk_counts = df['RiskLabel'].value_counts().sort_index()
    for label, count in risk_counts.items():
        pct = (count / len(df)) * 100
        print(f"  Class {label}: {count:,} ({pct:.1f}%)")

    # Plot target distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Original RiskLabel
    risk_counts.plot(kind='bar', ax=ax1, color=['green', 'yellow', 'orange', 'red'], alpha=0.7)
    ax1.set_xlabel('Risk Level', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Original RiskLabel Distribution', fontsize=14, fontweight='bold')
    ax1.set_xticklabels(['Healthy', 'Low Risk', 'Medium Risk', 'High Risk'], rotation=45)
    ax1.grid(axis='y', alpha=0.3)

    # Binary target
    df['binary_target'] = (df['RiskLabel'] > 0).astype(int)
    binary_counts = df['binary_target'].value_counts()
    binary_counts.plot(kind='bar', ax=ax2, color=['green', 'red'], alpha=0.7)
    ax2.set_xlabel('Class', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Binary Target Distribution', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(['Healthy', 'Cancer'], rotation=45)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "target_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[SAVED] Target distribution: {output_dir / 'target_distribution.png'}")

# ============================================================================
# 10. RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("10. PREPROCESSING RECOMMENDATIONS")
print("=" * 80)

recommendations = []

# Missing values
if len(missing_df) > 0:
    high_missing = missing_df[missing_df['Missing_Percentage'] > 50]
    if len(high_missing) > 0:
        recommendations.append(f"- DROP {len(high_missing)} columns with >50% missing values")

    moderate_missing = missing_df[(missing_df['Missing_Percentage'] > 5) & (missing_df['Missing_Percentage'] <= 50)]
    if len(moderate_missing) > 0:
        recommendations.append(f"- IMPUTE {len(moderate_missing)} columns with 5-50% missing (median for numeric)")
else:
    recommendations.append("- No missing values to handle")

# Duplicates
if duplicates > 0:
    recommendations.append(f"- REMOVE {duplicates:,} duplicate rows")
else:
    recommendations.append("- No duplicates to remove")

# Outliers
if outlier_summary:
    severe_outliers = outlier_df[outlier_df['Percentage'] > 10]
    if len(severe_outliers) > 0:
        recommendations.append(f"- HANDLE {len(severe_outliers)} features with >10% outliers (cap using IQR method)")
else:
    recommendations.append("- No severe outliers detected")

# Correlation
if target_col:
    low_corr = correlations[correlations < 0.05]
    if len(low_corr) > 0:
        recommendations.append(f"- CONSIDER REMOVING {len(low_corr)} features with correlation < 0.05")

print("\nRecommendations for preprocessing:")
for rec in recommendations:
    print(rec)

# Save recommendations
with open(output_dir / "preprocessing_recommendations.txt", 'w') as f:
    f.write("PREPROCESSING RECOMMENDATIONS\n")
    f.write("=" * 80 + "\n\n")
    for rec in recommendations:
        f.write(rec + "\n")

print(f"\n[SAVED] Recommendations: {output_dir / 'preprocessing_recommendations.txt'}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("EDA COMPLETE")
print("=" * 80)

print(f"\nAll results saved to: {output_dir}")
print("\nGenerated files:")
print("  - dataset_info.txt")
print("  - missing_values.csv & plot")
print("  - numerical_statistics.csv")
print("  - outliers_summary.csv & plot")
print("  - feature_distributions.png")
print("  - boxplots.png")
print("  - correlation_heatmap.png")
print("  - target_distribution.png")
print("  - preprocessing_recommendations.txt")

print("\n" + "=" * 80)