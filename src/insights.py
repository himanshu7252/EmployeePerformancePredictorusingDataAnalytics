from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_hr_insights(df: pd.DataFrame) -> str:
    """Create business-readable insights from model predictions."""
    total_employees = len(df)

    prediction_share = (
        df["predicted_performance"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_dict()
    )

    high_performer_rate_by_department = (
        df.assign(is_high=(df["predicted_performance"] == "High").astype(int))
        .groupby("department")["is_high"]
        .mean()
        .mul(100)
        .round(2)
        .sort_values(ascending=False)
    )

    at_risk_employees = df[
        (df["predicted_performance"] == "Low")
        & ((df["absenteeism_days"] >= 8) | (df["job_satisfaction_score"] <= 2.8))
    ]

    training_avg_by_prediction = (
        df.groupby("predicted_performance")["training_hours_last_year"].mean().round(2).to_dict()
    )

    lines = [
        "Employee Performance Predictor - HR Insight Summary",
        "=" * 58,
        f"Total employees analyzed: {total_employees}",
        "",
        "Predicted performance mix:",
    ]

    for label in ["High", "Medium", "Low"]:
        value = prediction_share.get(label, 0.0)
        lines.append(f"- {label}: {value:.2f}%")

    lines.extend(
        [
            "",
            "Top departments by predicted high performer rate:",
        ]
    )

    for department, rate in high_performer_rate_by_department.head(3).items():
        lines.append(f"- {department}: {rate:.2f}% high performers")

    lines.extend(
        [
            "",
            "Average training hours by predicted segment:",
            f"- High: {training_avg_by_prediction.get('High', 0.0):.2f}",
            f"- Medium: {training_avg_by_prediction.get('Medium', 0.0):.2f}",
            f"- Low: {training_avg_by_prediction.get('Low', 0.0):.2f}",
            "",
            f"Potential at-risk employees requiring intervention: {len(at_risk_employees)}",
            "",
            "Recommended actions:",
            "- Prioritize coaching plans for low performers with high absenteeism.",
            "- Replicate training practices from high performer departments.",
            "- Monitor overtime pressure and work-life balance for retention planning.",
        ]
    )

    return "\n".join(lines)


def save_insights(insight_text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(insight_text)
