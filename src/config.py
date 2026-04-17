from pathlib import Path

RANDOM_STATE = 42
N_EMPLOYEES = 1500
TEST_SIZE = 0.2

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RAW_DATA_PATH = RAW_DATA_DIR / "synthetic_employee_data.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "clean_employee_data.csv"
FEATURE_DATA_PATH = PROCESSED_DATA_DIR / "feature_engineered_data.csv"
MODEL_PATH = MODELS_DIR / "employee_performance_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "sample_predictions.csv"
INSIGHTS_PATH = OUTPUTS_DIR / "hr_insights.txt"

TARGET_COLUMN = "performance_category"
ID_COLUMN = "employee_id"

NUMERIC_FEATURES = [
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
    "salary_per_experience",
    "training_intensity",
    "overtime_pressure",
]

CATEGORICAL_FEATURES = [
    "gender",
    "department",
    "job_role",
    "education_level",
    "work_mode",
    "promotion_last_3_years",
    "experience_band",
]
