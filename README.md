# Machine Learning-Based UPI Fraud Detection Using SMOTE, PCA, and XGBoost

## Project Overview
This project builds an end-to-end fraud detection system for digital payment transactions using a machine learning workflow inspired by the SecureUPI methodology. The solution uses preprocessing, SMOTE for class imbalance handling, PCA for dimensionality reduction, and XGBoost for classification.

## Problem Statement
Digital payment platforms such as UPI require robust fraud detection systems that can identify suspicious transactions in real time. This project addresses that need by building a machine learning pipeline that can classify a transaction as either legitimate or fraudulent.

## Objectives
- Build a complete fraud detection pipeline for digital transactions.
- Prevent data leakage by applying preprocessing and sampling only on training data.
- Compare multiple classifiers and select the best-performing model.
- Save the trained model bundle for deployment.
- Integrate the model with a Flask web application.

## Base Paper Methodology
The implementation follows the SecureUPI research workflow:
1. Load transaction data.
2. Clean and preprocess the data.
3. Split into 80% training and 20% testing data.
4. Apply SMOTE only to the training data.
5. Scale features using StandardScaler.
6. Reduce dimensionality with PCA.
7. Train an XGBoost classifier.
8. Evaluate performance using accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and ROC curves.
9. Save the trained model and deploy it through Flask.

## Dataset Information
The project is designed to work with the PaySim dataset or a compatible digital payment fraud dataset. The expected columns include:
- step
- type
- amount
- nameOrig
- oldbalanceOrg
- newbalanceOrig
- nameDest
- oldbalanceDest
- newbalanceDest
- isFraud
- isFlaggedFraud

The target variable is isFraud.

## Installation
```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Setup
Place the PaySim CSV dataset inside the data/ folder. The training script will automatically search for CSV files inside that directory.

## Model Training
```bash
python -m src.train
```

## Running the Flask Application
```bash
python app.py
```

## GitHub Codespaces Instructions
The app is configured to run in GitHub Codespaces with:
```python
app.run(host="0.0.0.0", port=5000, debug=True)
```

## Author
J KISHOR
