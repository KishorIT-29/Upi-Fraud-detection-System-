from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import TARGET_COLUMN


REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw transaction dataset."""
    cleaned = df.copy()
    cleaned.columns = [col.strip() for col in cleaned.columns]

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    if "isFlaggedFraud" in cleaned.columns:
        cleaned = cleaned.drop(columns=["isFlaggedFraud"])

    for column in REQUIRED_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if "type" in cleaned.columns:
        cleaned["type"] = cleaned["type"].fillna("PAYMENT").astype(str).str.upper()

    for column in ["nameOrig", "nameDest"]:
        if column in cleaned.columns:
            cleaned = cleaned.drop(columns=[column])

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create useful derived features for fraud detection."""
    engineered = df.copy()
    if {"oldbalanceOrg", "amount", "newbalanceOrig"}.issubset(engineered.columns):
        engineered["origBalanceError"] = (
            engineered["oldbalanceOrg"] - engineered["amount"] - engineered["newbalanceOrig"]
        )
    else:
        engineered["origBalanceError"] = 0.0

    if {"oldbalanceDest", "amount", "newbalanceDest"}.issubset(engineered.columns):
        engineered["destBalanceError"] = (
            engineered["oldbalanceDest"] + engineered["amount"] - engineered["newbalanceDest"]
        )
    else:
        engineered["destBalanceError"] = 0.0

    return engineered


def build_feature_frame(df: pd.DataFrame, encoder: LabelEncoder | None = None) -> tuple[pd.DataFrame, LabelEncoder]:
    """Convert transaction rows into a machine-learning-ready feature matrix."""
    frame = df.copy()
    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "origBalanceError",
        "destBalanceError",
        "type_encoded",
    ]
    if all(column in frame.columns for column in numeric_columns):
        feature_frame = frame[numeric_columns].astype(float)
        return feature_frame, encoder or LabelEncoder()

    columns = list(dict.fromkeys(REQUIRED_COLUMNS + ["origBalanceError", "destBalanceError", "type"]))
    frame = frame.reindex(columns=columns, fill_value=0.0)
    frame = frame.fillna(0.0)

    if "type" not in frame.columns:
        frame["type"] = "PAYMENT"

    frame["type"] = frame["type"].astype(str).str.upper()
    if encoder is None:
        encoder = LabelEncoder()
        encoder.fit(frame["type"])

    frame["type_encoded"] = [
        encoder.transform([value])[0] if value in encoder.classes_ else -1
        for value in frame["type"]
    ]

    feature_frame = frame[numeric_columns].astype(float)
    return feature_frame, encoder


def fit_preprocessing(X_train: pd.DataFrame, encoder: LabelEncoder | None = None) -> dict[str, Any]:
    """Fit preprocessing components on the training set only."""
    feature_frame, encoder = build_feature_frame(X_train, encoder)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca = PCA(n_components=0.95, random_state=42)

    imputer.fit(feature_frame)
    scaled_train = scaler.fit_transform(imputer.transform(feature_frame))
    pca.fit(scaled_train)

    return {
        "encoder": encoder,
        "imputer": imputer,
        "scaler": scaler,
        "pca": pca,
        "feature_columns": list(feature_frame.columns),
    }


def transform_features(df: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    """Apply the fitted preprocessing steps to a dataset."""
    feature_frame, _ = build_feature_frame(df, bundle["encoder"])
    imputed = bundle["imputer"].transform(feature_frame)
    scaled = bundle["scaler"].transform(imputed)
    return bundle["pca"].transform(scaled)


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature table and target vector for model training."""
    cleaned = clean_dataset(df)
    engineered = engineer_features(cleaned)
    feature_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "origBalanceError",
        "destBalanceError",
    ]
    features = engineered[feature_columns].copy()
    target = engineered[TARGET_COLUMN]
    return features, target


def summarize_class_distribution(y_true: pd.Series | np.ndarray) -> dict[str, int]:
    """Create a summary of class counts."""
    values = pd.Series(y_true).astype(int)
    return {"legitimate": int((values == 0).sum()), "fraud": int((values == 1).sum())}
