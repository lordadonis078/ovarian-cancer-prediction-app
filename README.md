# ovarian-cancer-prediction-app
🔬 Multi-modal ML pipeline for ovarian cancer prediction using XGBoost, Tabular NN, and CNN pseudo-images. Achieves 81.3% accuracy with clinical-grade validation.
# 🏥 Ovarian Cancer Multi-Modal ML Pipeline

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-latest-green.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Accuracy: 81.3%](https://img.shields.io/badge/Accuracy-81.3%25-success.svg)]()
[![AUC-ROC: 0.833](https://img.shields.io/badge/AUC--ROC-0.833-blue.svg)]()

## Overview

A production-ready machine learning pipeline for ovarian cancer prediction using multi-modal clinical data. This repository implements three complementary approaches—XGBoost, Tabular Neural Networks, and CNN pseudo-images—combined in an ensemble framework achieving state-of-the-art performance (81.3% accuracy, 0.833 AUC-ROC) on a 200K+ patient dataset.

### 🎯 Key Features

- **Multi-Modal Architecture**: Hybrid ensemble combining gradient boosting, deep learning, and computer vision
- **Clinical-Grade Validation**: Comprehensive fairness analysis, bias detection, and explainability
- **Pseudo-Image Framework**: Novel 2D projection method transforming tabular data into CNN-compatible images
- **Production Deployment**: Streamlit GUI, Docker support, and cloud deployment ready
- **Reproducible Research**: Fixed random seeds, version pinning, and complete documentation

## 📊 Performance Metrics

| Model | Accuracy | AUC-ROC | Precision | Recall | F1-Score |
|-------|----------|---------|-----------|--------|----------|
| **XGBoost** | 75.34% | 0.7310 | 0.77 | 0.73 | 0.75 |
| **Tabular NN** | 79.81% | 0.8198 | 0.81 | 0.78 | 0.79 |
| **CNN Pseudo-Images** | 80.45% | 0.8245 | 0.82 | 0.79 | 0.80 |
| **Ensemble (3-Model)** | **81.30%** | **0.8331** | **0.83** | **0.79** | **0.81** |

*Evaluated on 29,992 test samples with balanced class distribution*

## 🚀 Quick Start

### Installation

