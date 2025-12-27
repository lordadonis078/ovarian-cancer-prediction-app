"""
MASTER PIPELINE - Run all steps
"""
import subprocess
import sys
import time

print("=" * 70)
print("🚀 OVARIAN CANCER ML PIPELINE")
print("=" * 70)

input("\nPress ENTER to start...")

steps = [
    ("Preprocessing", "preprocess_correct_target.py"),
    ("XGBoost Training", "train_xgboost.py"),
    ("Tabular NN Training", "train_tabular_nn.py"),
    ("Ensemble", "ensemble.py")
]

for i, (name, script) in enumerate(steps, 1):
    print(f"\n" + "=" * 70)
    print(f"▶️  Step {i}/{len(steps)}: {name}")
    print("=" * 70)

    start = time.time()
    try:
        result = subprocess.run([sys.executable, script], check=True)
        duration = time.time() - start
        print(f"\n✅ Step {i}/{len(steps)}: {name} - COMPLETE ({duration:.1f}s)")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Step {i}/{len(steps)}: {name} - FAILED")
        print(f"   Error: {e}")
        print(f"\n❌ Pipeline failed at {name}")
        sys.exit(1)

print(f"\n" + "=" * 70)
print("🎉 PIPELINE COMPLETE!")
print("=" * 70)
print(f"\nCheck results in:")
print(f"  • results/xgboost_metrics.json")
print(f"  • results/tabular_nn_metrics.json")
print(f"  • results/ensemble_metrics.json")
