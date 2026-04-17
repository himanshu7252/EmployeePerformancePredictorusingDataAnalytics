from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def _sample_job_roles(departments: np.ndarray, rng: np.random.Generator) -> list[str]:
    role_map = {
        "Engineering": ["Software Engineer", "Data Analyst"],
        "Sales": ["Sales Executive", "Account Manager"],
        "Operations": ["Operations Manager", "Process Analyst"],
        "Marketing": ["Marketing Specialist", "Content Strategist"],
        "Finance": ["Financial Analyst", "Accountant"],
        "Support": ["Support Engineer", "Customer Success"],
        "HR": ["HR Specialist", "Recruiter"],
    }
    return [str(rng.choice(role_map[dept])) for dept in departments]


def _introduce_missing_values(
    df: pd.DataFrame,
    rng: np.random.Generator,
    fraction: float = 0.02,
) -> pd.DataFrame:
    """Inject missing values to make preprocessing realistic."""
    output = df.copy()
    columns_to_corrupt = [
        "training_hours_last_year",
        "manager_feedback_score",
        "job_satisfaction_score",
        "work_mode",
    ]
    missing_count = max(1, int(len(output) * fraction))

    for column in columns_to_corrupt:
        idx = rng.choice(output.index, size=missing_count, replace=False)
        output.loc[idx, column] = np.nan

    return output


def generate_synthetic_employee_data(
    n_samples: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic employee records for a performance prediction project."""
    rng = np.random.default_rng(random_state)

    employee_ids = [f"EMP{10000 + index}" for index in range(n_samples)]

    age = rng.integers(22, 60, size=n_samples)
    years_experience = np.array([rng.integers(0, max(1, value - 20)) for value in age])
    tenure_years = np.array([rng.integers(0, max(1, exp + 2)) for exp in years_experience])

    gender = rng.choice(["Female", "Male", "Non-Binary"], p=[0.46, 0.50, 0.04], size=n_samples)

    departments = rng.choice(
        ["Engineering", "Sales", "Operations", "Marketing", "Finance", "Support", "HR"],
        p=[0.22, 0.18, 0.16, 0.13, 0.12, 0.11, 0.08],
        size=n_samples,
    )

    job_roles = _sample_job_roles(departments, rng)

    education_level = rng.choice(
        ["Bachelor", "Master", "Diploma", "PhD"],
        p=[0.50, 0.28, 0.18, 0.04],
        size=n_samples,
    )

    work_mode = rng.choice(["On-site", "Hybrid", "Remote"], p=[0.42, 0.38, 0.20], size=n_samples)

    role_base_salary_map = {
        "Software Engineer": 7600,
        "Data Analyst": 7000,
        "Sales Executive": 5200,
        "Account Manager": 6400,
        "Operations Manager": 6800,
        "Process Analyst": 5900,
        "Marketing Specialist": 5600,
        "Content Strategist": 5300,
        "Financial Analyst": 7100,
        "Accountant": 5900,
        "Support Engineer": 5400,
        "Customer Success": 5000,
        "HR Specialist": 5200,
        "Recruiter": 4900,
    }

    department_multiplier_map = {
        "Engineering": 1.12,
        "Sales": 1.02,
        "Operations": 1.04,
        "Marketing": 1.00,
        "Finance": 1.10,
        "Support": 0.98,
        "HR": 0.97,
    }

    role_base_salary = pd.Series(job_roles).map(role_base_salary_map).to_numpy(dtype=float)
    department_multiplier = pd.Series(departments).map(department_multiplier_map).to_numpy(dtype=float)

    monthly_salary = (
        role_base_salary * department_multiplier
        + (years_experience * 230)
        + rng.normal(0, 450, size=n_samples)
    )
    monthly_salary = np.clip(monthly_salary, 2500, 22000)

    overtime_by_department = {
        "Engineering": 22,
        "Sales": 19,
        "Operations": 24,
        "Marketing": 18,
        "Finance": 16,
        "Support": 20,
        "HR": 14,
    }

    overtime_mean = pd.Series(departments).map(overtime_by_department).to_numpy(dtype=float)
    overtime_hours = np.clip(rng.normal(overtime_mean, 6.5, size=n_samples), 0, 55)

    absenteeism_days = np.clip(rng.poisson(4, size=n_samples) + rng.normal(0, 1.0, size=n_samples), 0, 25)

    training_hours_last_year = np.clip(rng.normal(22 + (years_experience * 0.7), 10, size=n_samples), 0, 90)

    project_success_base = (
        0.44
        + (0.015 * np.minimum(years_experience, 20))
        + (0.002 * training_hours_last_year)
        - (0.010 * absenteeism_days)
    )
    project_success_rate = np.clip(project_success_base + rng.normal(0, 0.10, size=n_samples), 0.15, 0.98)

    manager_feedback_score = np.clip(
        2.1 + (2.8 * project_success_rate) - (0.03 * absenteeism_days) + rng.normal(0, 0.50, size=n_samples),
        1,
        5,
    )

    work_mode_bonus_map = {"Remote": 0.35, "Hybrid": 0.20, "On-site": 0.00}
    work_mode_bonus = pd.Series(work_mode).map(work_mode_bonus_map).to_numpy(dtype=float)

    job_satisfaction_score = np.clip(
        2.2
        + work_mode_bonus
        + (0.70 * project_success_rate)
        - (0.01 * absenteeism_days)
        + rng.normal(0, 0.55, size=n_samples),
        1,
        5,
    )

    work_life_balance_score = np.clip(
        2.5 + work_mode_bonus - (overtime_hours / 35) + rng.normal(0, 0.60, size=n_samples),
        1,
        5,
    )

    engagement_score = np.clip(
        28 + (8 * job_satisfaction_score) + (26 * project_success_rate) + rng.normal(0, 8, size=n_samples),
        0,
        100,
    )

    commute_distance_km = np.clip(rng.gamma(shape=2.8, scale=5.2, size=n_samples), 1, 55)

    certifications_count = np.clip(rng.poisson(1.5 + (years_experience / 8), size=n_samples), 0, 10)

    promotion_probability = np.clip(
        0.03
        + (0.018 * tenure_years)
        + (0.04 * (manager_feedback_score > 4.1))
        + (0.03 * (project_success_rate > 0.75)),
        0,
        0.85,
    )
    promotion_last_3_years = np.where(rng.random(n_samples) < promotion_probability, "Yes", "No")

    department_bonus_map = {
        "Engineering": 3.0,
        "Sales": 2.0,
        "Operations": 1.5,
        "Marketing": 1.0,
        "Finance": 2.5,
        "Support": 0.5,
        "HR": 1.2,
    }
    department_bonus = pd.Series(departments).map(department_bonus_map).to_numpy(dtype=float)

    performance_score = (
        35 * project_success_rate
        + 18 * (manager_feedback_score / 5.0)
        + 10 * (job_satisfaction_score / 5.0)
        + 8 * (work_life_balance_score / 5.0)
        + 0.15 * engagement_score
        + 0.13 * training_hours_last_year
        + 0.9 * years_experience
        + 1.4 * certifications_count
        + department_bonus
        + np.where(promotion_last_3_years == "Yes", 4.0, 0.0)
        - 1.2 * absenteeism_days
        - 0.45 * np.maximum(overtime_hours - 30, 0)
        + rng.normal(0, 6, size=n_samples)
    )

    performance_score = np.clip(performance_score, 0, 100)
    performance_category = pd.cut(
        performance_score,
        bins=[-0.01, 45, 72, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    dataset = pd.DataFrame(
        {
            "employee_id": employee_ids,
            "age": age.astype(int),
            "gender": gender,
            "department": departments,
            "job_role": job_roles,
            "education_level": education_level,
            "work_mode": work_mode,
            "years_experience": years_experience.astype(int),
            "tenure_years": tenure_years.astype(int),
            "monthly_salary": np.round(monthly_salary, 2),
            "training_hours_last_year": np.round(training_hours_last_year, 2),
            "absenteeism_days": np.round(absenteeism_days, 2),
            "project_success_rate": np.round(project_success_rate, 3),
            "manager_feedback_score": np.round(manager_feedback_score, 2),
            "overtime_hours": np.round(overtime_hours, 2),
            "job_satisfaction_score": np.round(job_satisfaction_score, 2),
            "work_life_balance_score": np.round(work_life_balance_score, 2),
            "commute_distance_km": np.round(commute_distance_km, 2),
            "certifications_count": certifications_count.astype(int),
            "engagement_score": np.round(engagement_score, 2),
            "promotion_last_3_years": promotion_last_3_years,
            "performance_score": np.round(performance_score, 2),
            "performance_category": performance_category,
        }
    )

    return _introduce_missing_values(dataset, rng, fraction=0.02)


def save_dataset(df: pd.DataFrame, file_path: str | Path) -> None:
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
