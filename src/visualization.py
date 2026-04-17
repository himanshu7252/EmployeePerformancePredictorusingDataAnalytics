from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_target_distribution(df: pd.DataFrame, target_column: str, path: Path) -> None:
    plt.figure(figsize=(8, 5))
    order = ["Low", "Medium", "High"]
    ax = sns.countplot(
        data=df,
        x=target_column,
        hue=target_column,
        dodge=False,
        legend=False,
        order=order,
        palette=["#d64550", "#f4a259", "#4c9f70"],
    )
    ax.set_title("Performance Category Distribution")
    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Employees")
    _save_plot(path)


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    numeric_df = df.select_dtypes(include=["number"])
    selected_columns = [
        "years_experience",
        "monthly_salary",
        "training_hours_last_year",
        "absenteeism_days",
        "project_success_rate",
        "manager_feedback_score",
        "overtime_hours",
        "job_satisfaction_score",
        "work_life_balance_score",
        "engagement_score",
        "performance_score",
    ]
    usable_columns = [column for column in selected_columns if column in numeric_df.columns]

    plt.figure(figsize=(11, 8))
    sns.heatmap(
        numeric_df[usable_columns].corr(),
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.3,
    )
    plt.title("Correlation Heatmap (Key Numeric Features)")
    _save_plot(path)


def plot_training_vs_score(df: pd.DataFrame, target_column: str, path: Path) -> None:
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="training_hours_last_year",
        y="performance_score",
        hue=target_column,
        palette={"Low": "#d64550", "Medium": "#f4a259", "High": "#4c9f70"},
        alpha=0.7,
        s=40,
    )
    plt.title("Training Hours vs Performance Score")
    plt.xlabel("Training Hours (Last Year)")
    plt.ylabel("Performance Score")
    _save_plot(path)


def plot_confusion_matrix(confusion, labels: list[str], path: Path) -> None:
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    _save_plot(path)


def plot_department_high_performer_rate(df: pd.DataFrame, prediction_column: str, path: Path) -> None:
    summary = (
        df.assign(is_high=(df[prediction_column] == "High").astype(int))
        .groupby("department", as_index=False)["is_high"]
        .mean()
        .sort_values("is_high", ascending=False)
    )

    plt.figure(figsize=(9, 6))
    ax = sns.barplot(data=summary, x="is_high", y="department", color="#2a9d8f")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.title("Predicted High Performer Rate by Department")
    plt.xlabel("High Performer Share")
    plt.ylabel("Department")
    _save_plot(path)
