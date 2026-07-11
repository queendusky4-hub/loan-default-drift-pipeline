# 🚀 Loan Default Drift Pipeline

## Overview
An end-to-end MLOps project that detects model drift using Population Stability Index (PSI), automatically retrains a loan default prediction model, tracks experiments with MLflow, and versions data pipelines using DVC.

## Features
- 📊 Synthetic loan data (2021–2024)
- 📈 Population Stability Index (PSI) drift detection
- 🤖 Automatic model retraining
- 📦 MLflow experiment tracking
- 🔄 DVC data versioning
- 🌲 Random Forest classifier
- 📉 Performance monitoring (ROC-AUC)

## Tech Stack
- Python
- Scikit-learn
- MLflow
- DVC
- Pandas
- NumPy
- YAML

## Project Structure

```text
ml-drift-pipeline/
├── src/
├── data/
├── models/
├── params.yaml
├── dvc.yaml
├── requirements.txt
└── README.md