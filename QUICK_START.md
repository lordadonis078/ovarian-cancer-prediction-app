# Quick Start

## 3 Minutes

```bash
# Install
pip install numpy pandas scikit-learn xgboost torch matplotlib seaborn tqdm

# Place Ovarian_patient_data.csv in this folder

# Check data
python analyze_correlations.py

# Run (if data is good)
python RUN_PIPELINE.py

# Check results
python -c "import json; print(json.load(open('results/ensemble_metrics.json'))['accuracy']*100)"
```

Done!
