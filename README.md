# Ovarian Cancer ML Pipeline
XGBoost + Tabular Neural Network + Ensemble

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Place data  
# Copy Ovarian_patient_data.csv to this folder

# 3. Check data quality
python analyze_correlations.py

# 4. Run
python RUN_PIPELINE.py
```

## Files

- **analyze_correlations.py** - Check if data has signal (run FIRST!)
- **preprocess_correct_target.py** - Data preprocessing
- **train_xgboost.py** - XGBoost model training
- **train_tabular_nn.py** - Neural network training
- **ensemble.py** - Combine both models
- **RUN_PIPELINE.py** - Run all steps

## Expected Results

**Good data (correlations > 0.30):**
- Accuracy: 70-85%

**Bad data (correlations < 0.15):**
- Accuracy: ~50% (random, data has no signal)

## Checking Results

```bash
python -c "import json; print(json.load(open('results/ensemble_metrics.json'))['accuracy']*100, '%')"
```

Good luck! 🚀
