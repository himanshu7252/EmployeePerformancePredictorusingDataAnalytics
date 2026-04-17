from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    CLEAN_DATA_PATH,
    FEATURE_DATA_PATH,
    FIGURES_DIR,
    ID_COLUMN,
    INSIGHTS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_EMPLOYEES,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    PREDICTIONS_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generation import generate_synthetic_employee_data
from src.insights import generate_hr_insights, save_insights
from src.modeling import evaluate_classifier, save_metrics, save_model, train_classifier
from src.preprocessing import build_preprocessor, clean_employee_data, engineer_features, split_dataset
from src.visualization import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_department_high_performer_rate,
    plot_target_distribution,
    plot_training_vs_score,
)


def ensure_directories() -> None:
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def run_pipeline() -> None:
    print("Phase 1/10: Setting up folders...")
    ensure_directories()

    print("Phase 2/10: Generating synthetic employee dataset...")
    raw_df = generate_synthetic_employee_data(n_samples=N_EMPLOYEES, random_state=RANDOM_STATE)
    raw_df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved raw data to: {RAW_DATA_PATH}")

    print("Phase 3/10: Cleaning data...")
    clean_df = clean_employee_data(raw_df)
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Saved cleaned data to: {CLEAN_DATA_PATH}")

    print("Phase 4/10: Running EDA visualizations...")
    plot_target_distribution(clean_df, TARGET_COLUMN, FIGURES_DIR / "target_distribution.png")
    plot_training_vs_score(clean_df, TARGET_COLUMN, FIGURES_DIR / "training_vs_score.png")
    plot_correlation_heatmap(clean_df, FIGURES_DIR / "correlation_heatmap.png")

    print("Phase 5/10: Performing feature engineering...")
    feature_df = engineer_features(clean_df)
    feature_df.to_csv(FEATURE_DATA_PATH, index=False)
    print(f"Saved feature engineered data to: {FEATURE_DATA_PATH}")

    print("Phase 6/10: Training model...")
    X_train, X_test, y_train, y_test = split_dataset(
        feature_df,
        target_column=TARGET_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(
        feature_columns=X_train.columns,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    model = train_classifier(preprocessor, X_train, y_train, random_state=RANDOM_STATE)
    save_model(model, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")

    print("Phase 7/10: Evaluating model...")
    metrics, confusion, labels, y_pred, report = evaluate_classifier(model, X_test, y_test)
    save_metrics(metrics, report, METRICS_PATH)
    plot_confusion_matrix(confusion, labels, FIGURES_DIR / "confusion_matrix.png")

    test_result_df = X_test.copy()
    test_result_df["actual_performance"] = y_test.values
    test_result_df["predicted_performance"] = y_pred
    test_result_df.to_csv(OUTPUTS_DIR / "test_set_predictions.csv", index=False)

    print("Phase 8/10: Generating HR insights...")
    full_features = feature_df.drop(columns=[TARGET_COLUMN, "performance_score", ID_COLUMN])
    feature_df["predicted_performance"] = model.predict(full_features)

    sample_columns = [
        ID_COLUMN,
        "department",
        "job_role",
        "training_hours_last_year",
        "project_success_rate",
        TARGET_COLUMN,
        "predicted_performance",
    ]
    feature_df[sample_columns].head(30).to_csv(PREDICTIONS_PATH, index=False)

    insights_text = generate_hr_insights(feature_df)
    save_insights(insights_text, INSIGHTS_PATH)

    print("Phase 9/10: Building final business visualizations...")
    plot_department_high_performer_rate(
        feature_df,
        prediction_column="predicted_performance",
        path=FIGURES_DIR / "department_high_performer_rate.png",
    )

    print("Phase 10/10: Pipeline completed.")
    print("\nEvaluation Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"- {metric_name}: {metric_value:.4f}")

    print("\nArtifacts created:")
    print(f"- Raw data: {RAW_DATA_PATH}")
    print(f"- Clean data: {CLEAN_DATA_PATH}")
    print(f"- Features: {FEATURE_DATA_PATH}")
    print(f"- Model: {MODEL_PATH}")
    print(f"- Metrics: {METRICS_PATH}")
    print(f"- Sample predictions: {PREDICTIONS_PATH}")
    print(f"- HR insights: {INSIGHTS_PATH}")
    print(f"- Figures folder: {FIGURES_DIR}")


if __name__ == "__main__":
    run_pipeline()
