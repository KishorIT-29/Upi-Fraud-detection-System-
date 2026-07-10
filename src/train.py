from __future__ import annotations

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import MODEL_PATH, RESULTS_DIR, TARGET_COLUMN
from .data_loader import load_dataset
from .evaluate import (
    calculate_metrics,
    report_classification,
    save_comparison_chart,
    save_confusion_matrix,
    save_results_csv,
    save_roc_curve,
)
from .preprocessing import (
    build_feature_frame,
    fit_preprocessing,
    prepare_dataset,
    summarize_class_distribution,
    transform_features,
)


MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(probability=True, random_state=42),
    "Naive Bayes": GaussianNB(),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    ),
}


def train_models() -> dict[str, object]:
    """Train and evaluate the requested models using a leakage-safe pipeline."""
    df = load_dataset()
    features, target = prepare_dataset(df)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    print("Class distribution before SMOTE:", summarize_class_distribution(y_train))

    encoder = build_feature_frame(X_train)[1]
    X_train_encoded, _ = build_feature_frame(X_train, encoder)
    X_test_encoded, _ = build_feature_frame(X_test, encoder)

    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_encoded, y_train)
    print("Class distribution after SMOTE:", summarize_class_distribution(y_train_resampled))

    preprocessing_bundle = fit_preprocessing(X_train_resampled, encoder)
    X_train_transformed = transform_features(X_train_resampled, preprocessing_bundle)
    X_test_transformed = transform_features(X_test_encoded, preprocessing_bundle)

    results = []
    for name, model in MODELS.items():
        model.fit(X_train_transformed, y_train_resampled)
        y_pred = model.predict(X_test_transformed)
        y_prob = model.predict_proba(X_test_transformed)[:, 1]
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        results.append({"model": name, **metrics, "classification_report": report_classification(y_test, y_pred)})

    results_df = pd.DataFrame(results)
    best_model_name = results_df.sort_values(by=["recall", "f1", "roc_auc"], ascending=False).iloc[0]["model"]
    best_model = MODELS[best_model_name]
    best_model.fit(X_train_transformed, y_train_resampled)
    y_pred = best_model.predict(X_test_transformed)
    y_prob = best_model.predict_proba(X_test_transformed)[:, 1]

    save_confusion_matrix(y_test, y_pred, RESULTS_DIR / "confusion_matrix.png")
    save_roc_curve(y_test, y_prob, RESULTS_DIR / "roc_curve.png")
    save_comparison_chart(results_df, "accuracy", RESULTS_DIR / "model_accuracy.png")
    save_comparison_chart(results_df, "recall", RESULTS_DIR / "model_recall.png")
    save_comparison_chart(results_df, "f1", RESULTS_DIR / "model_f1.png")
    save_results_csv(results_df, RESULTS_DIR / "model_comparison.csv")

    artifact = {
        "model": best_model,
        "preprocessing": preprocessing_bundle,
        "feature_names": list(X_train_resampled.columns),
        "target_column": TARGET_COLUMN,
    }
    joblib.dump(artifact, MODEL_PATH)

    print("Model comparison results:")
    print(results_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))
    print(f"Best model selected: {best_model_name}")
    return artifact


def main() -> None:
    """Entry point for training the fraud detection pipeline."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_models()


if __name__ == "__main__":
    main()
