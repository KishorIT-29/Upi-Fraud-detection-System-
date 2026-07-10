from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import MODEL_PATH
from .preprocessing import build_feature_frame, engineer_features


def load_model_artifact(model_path: Path | str | None = None) -> dict[str, Any]:
    """Load the saved fraud detection model artifact."""
    artifact_path = Path(model_path or MODEL_PATH)
    if not artifact_path.exists():
        raise FileNotFoundError("Trained model not found. Please run python -m src.train first.")
    return joblib.load(artifact_path)


def predict_transaction(payload: dict[str, Any], model_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict whether a single transaction is legitimate or fraudulent."""
    bundle = model_bundle or load_model_artifact()
    frame = pd.DataFrame([payload])
    frame.columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    frame = engineer_features(frame)
    feature_frame, _ = build_feature_frame(frame, bundle["preprocessing"]["encoder"])
    transformed = bundle["preprocessing"]["pca"].transform(
        bundle["preprocessing"]["scaler"].transform(
            bundle["preprocessing"]["imputer"].transform(feature_frame)
        )
    )
    probability = float(bundle["model"].predict_proba(transformed)[0, 1])
    prediction = int(probability >= 0.5)
    risk_score = round(probability * 100, 2)
    if prediction == 1:
        status = "Fraudulent Transaction"
        recommendation = "High-risk transaction. Review or block the transaction."
    else:
        status = "Legitimate Transaction"
        recommendation = "The transaction appears legitimate."

    return {
        "prediction": status,
        "risk_score": risk_score,
        "probability": probability,
        "recommendation": recommendation,
    }
