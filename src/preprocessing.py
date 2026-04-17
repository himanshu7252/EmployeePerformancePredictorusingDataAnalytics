from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_employee_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates, fill missing values, and enforce valid ranges."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["employee_id"], keep="first").reset_index(drop=True)

    numeric_columns = [
        "age",
        "years_experience",
        "tenure_years",
        "monthly_salary",
        "training_hours_last_year",
        "absenteeism_days",
        "project_success_rate",
        "manager_feedback_score",
        "overtime_hours",
        "job_satisfaction_score",
        "work_life_balance_score",
        "commute_distance_km",
        "certifications_count",
        "engagement_score",
        "performance_score",
    ]

    categorical_columns = [
        "gender",
        "department",
        "job_role",
        "education_level",
        "work_mode",
        "promotion_last_3_years",
        "performance_category",
    ]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    for column in categorical_columns:
        mode_value = cleaned[column].mode(dropna=True)
        fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
        cleaned[column] = cleaned[column].fillna(fill_value)

    cleaned["age"] = cleaned["age"].clip(18, 65)
    cleaned["years_experience"] = cleaned["years_experience"].clip(0, 45)
    cleaned["tenure_years"] = cleaned["tenure_years"].clip(0, 40)
    cleaned["project_success_rate"] = cleaned["project_success_rate"].clip(0, 1)
    cleaned["manager_feedback_score"] = cleaned["manager_feedback_score"].clip(1, 5)
    cleaned["job_satisfaction_score"] = cleaned["job_satisfaction_score"].clip(1, 5)
    cleaned["work_life_balance_score"] = cleaned["work_life_balance_score"].clip(1, 5)
    cleaned["engagement_score"] = cleaned["engagement_score"].clip(0, 100)
    cleaned["performance_score"] = cleaned["performance_score"].clip(0, 100)
    cleaned["performance_category"] = cleaned["performance_category"].str.title()

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create business-friendly engineered features for the ML model."""
    featured = df.copy()

    featured["salary_per_experience"] = featured["monthly_salary"] / (featured["years_experience"] + 1)
    featured["training_intensity"] = featured["training_hours_last_year"] / (featured["tenure_years"] + 1)
    featured["overtime_pressure"] = featured["overtime_hours"] / (featured["work_life_balance_score"] + 1)

    featured["experience_band"] = pd.cut(
        featured["years_experience"],
        bins=[-1, 2, 5, 10, 50],
        labels=["Entry", "Junior", "Mid", "Senior"],
    ).astype(str)

    return featured


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    random_state: int,
):
    """Split the feature set and labels for supervised learning."""
    drop_columns = [target_column, "performance_score", "employee_id"]
    existing_drop_columns = [column for column in drop_columns if column in df.columns]

    X = df.drop(columns=existing_drop_columns)
    y = df[target_column]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(
    feature_columns: Iterable[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a preprocessing pipeline for numeric and categorical variables."""
    available_columns = set(feature_columns)
    active_numeric_features = [column for column in numeric_features if column in available_columns]
    active_categorical_features = [column for column in categorical_features if column in available_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, active_numeric_features),
            ("categorical", categorical_pipeline, active_categorical_features),
        ],
        remainder="drop",
    )
