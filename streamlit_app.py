from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "employee_performance_model.joblib"
METRICS_PATH = ROOT_DIR / "outputs" / "model_metrics.json"
SAMPLE_PREDICTIONS_PATH = ROOT_DIR / "outputs" / "sample_predictions.csv"
TEST_PREDICTIONS_PATH = ROOT_DIR / "outputs" / "test_set_predictions.csv"
INSIGHTS_PATH = ROOT_DIR / "outputs" / "hr_insights.txt"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

ROLE_MAP = {
    "Engineering": ["Software Engineer", "Data Analyst"],
    "Sales": ["Sales Executive", "Account Manager"],
    "Operations": ["Operations Manager", "Process Analyst"],
    "Marketing": ["Marketing Specialist", "Content Strategist"],
    "Finance": ["Financial Analyst", "Accountant"],
    "Support": ["Support Engineer", "Customer Success"],
    "HR": ["HR Specialist", "Recruiter"],
}


def _experience_band(years_experience: int) -> str:
    if years_experience <= 2:
        return "Entry"
    if years_experience <= 5:
        return "Junior"
    if years_experience <= 10:
        return "Mid"
    return "Senior"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def render_dashboard() -> None:
    st.subheader("Project Dashboard")

    metrics_payload = load_metrics()
    metrics = metrics_payload.get("metrics", {})

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
    metric_col2.metric("Weighted Precision", f"{metrics.get('precision_weighted', 0):.3f}")
    metric_col3.metric("Weighted Recall", f"{metrics.get('recall_weighted', 0):.3f}")
    metric_col4.metric("Weighted F1", f"{metrics.get('f1_weighted', 0):.3f}")

    left, right = st.columns(2)
    with left:
        if (FIGURES_DIR / "target_distribution.png").exists():
            st.image(str(FIGURES_DIR / "target_distribution.png"), caption="Target Distribution")
        if (FIGURES_DIR / "correlation_heatmap.png").exists():
            st.image(str(FIGURES_DIR / "correlation_heatmap.png"), caption="Correlation Heatmap")
        if (FIGURES_DIR / "confusion_matrix.png").exists():
            st.image(str(FIGURES_DIR / "confusion_matrix.png"), caption="Confusion Matrix")

    with right:
        if (FIGURES_DIR / "training_vs_score.png").exists():
            st.image(str(FIGURES_DIR / "training_vs_score.png"), caption="Training vs Performance Score")
        if (FIGURES_DIR / "department_high_performer_rate.png").exists():
            st.image(
                str(FIGURES_DIR / "department_high_performer_rate.png"),
                caption="Predicted High Performer Share by Department",
            )

    st.subheader("Sample Predictions")
    sample_df = load_csv(SAMPLE_PREDICTIONS_PATH)
    if sample_df.empty:
        st.warning("No sample predictions found. Run main.py first.")
    else:
        st.dataframe(sample_df.head(20), width="stretch")

    st.subheader("Predicted Segment Distribution (Test Set)")
    test_df = load_csv(TEST_PREDICTIONS_PATH)
    if not test_df.empty and "predicted_performance" in test_df.columns:
        distribution = (
            test_df["predicted_performance"]
            .value_counts(normalize=True)
            .mul(100)
            .rename("percentage")
            .sort_index()
            .round(2)
        )
        st.bar_chart(distribution)
    else:
        st.info("No test prediction file found yet.")

    st.subheader("HR Insights")
    if INSIGHTS_PATH.exists():
        st.text(INSIGHTS_PATH.read_text(encoding="utf-8"))
    else:
        st.info("No HR insights file found yet.")


def render_prediction_form() -> None:
    st.subheader("Predict Employee Performance")

    model = load_model()
    if model is None:
        st.error("Model file not found. Run main.py first to train and save the model.")
        return

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=65, value=30)
            gender = st.selectbox("Gender", ["Female", "Male", "Non-Binary"])
            department = st.selectbox("Department", list(ROLE_MAP.keys()))
            education_level = st.selectbox("Education Level", ["Diploma", "Bachelor", "Master", "PhD"])
            work_mode = st.selectbox("Work Mode", ["On-site", "Hybrid", "Remote"])
            years_experience = st.number_input("Years of Experience", min_value=0, max_value=45, value=5)
            tenure_years = st.number_input("Tenure (Years)", min_value=0, max_value=40, value=3)
            monthly_salary = st.number_input("Monthly Salary", min_value=2500.0, max_value=30000.0, value=7000.0)

        with col2:
            training_hours_last_year = st.number_input(
                "Training Hours Last Year",
                min_value=0.0,
                max_value=120.0,
                value=25.0,
            )
            absenteeism_days = st.number_input("Absenteeism Days", min_value=0.0, max_value=30.0, value=3.0)
            project_success_rate = st.number_input(
                "Project Success Rate (0 to 1)",
                min_value=0.0,
                max_value=1.0,
                value=0.65,
                step=0.01,
            )
            manager_feedback_score = st.number_input(
                "Manager Feedback Score (1 to 5)",
                min_value=1.0,
                max_value=5.0,
                value=3.8,
                step=0.1,
            )
            overtime_hours = st.number_input("Overtime Hours", min_value=0.0, max_value=80.0, value=15.0)
            job_satisfaction_score = st.number_input(
                "Job Satisfaction Score (1 to 5)",
                min_value=1.0,
                max_value=5.0,
                value=3.5,
                step=0.1,
            )
            work_life_balance_score = st.number_input(
                "Work-Life Balance Score (1 to 5)",
                min_value=1.0,
                max_value=5.0,
                value=3.2,
                step=0.1,
            )

        with col3:
            commute_distance_km = st.number_input(
                "Commute Distance (Km)",
                min_value=0.0,
                max_value=80.0,
                value=12.0,
            )
            certifications_count = st.number_input("Certifications Count", min_value=0, max_value=15, value=2)
            engagement_score = st.number_input(
                "Engagement Score (0 to 100)",
                min_value=0.0,
                max_value=100.0,
                value=65.0,
            )
            promotion_last_3_years = st.selectbox("Promoted in Last 3 Years", ["No", "Yes"])

        job_role = st.selectbox("Job Role", ROLE_MAP[department])

        submitted = st.form_submit_button("Predict Performance")

    if submitted:
        salary_per_experience = monthly_salary / (years_experience + 1)
        training_intensity = training_hours_last_year / (tenure_years + 1)
        overtime_pressure = overtime_hours / (work_life_balance_score + 1)
        experience_band = _experience_band(int(years_experience))

        input_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "gender": gender,
                    "department": department,
                    "job_role": job_role,
                    "education_level": education_level,
                    "work_mode": work_mode,
                    "years_experience": years_experience,
                    "tenure_years": tenure_years,
                    "monthly_salary": monthly_salary,
                    "training_hours_last_year": training_hours_last_year,
                    "absenteeism_days": absenteeism_days,
                    "project_success_rate": project_success_rate,
                    "manager_feedback_score": manager_feedback_score,
                    "overtime_hours": overtime_hours,
                    "job_satisfaction_score": job_satisfaction_score,
                    "work_life_balance_score": work_life_balance_score,
                    "commute_distance_km": commute_distance_km,
                    "certifications_count": certifications_count,
                    "engagement_score": engagement_score,
                    "promotion_last_3_years": promotion_last_3_years,
                    "salary_per_experience": salary_per_experience,
                    "training_intensity": training_intensity,
                    "overtime_pressure": overtime_pressure,
                    "experience_band": experience_band,
                }
            ]
        )

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame(
            {
                "class": list(model.classes_),
                "probability": probabilities,
            }
        ).sort_values("probability", ascending=False)

        st.success(f"Predicted Performance Category: {prediction}")
        st.write("Prediction confidence by class")
        st.dataframe(prob_df, width="stretch", hide_index=True)
        st.bar_chart(prob_df.set_index("class"))


def main() -> None:
    st.set_page_config(
        page_title="Employee Performance Predictor",
        page_icon="📈",
        layout="wide",
    )

    st.title("Employee Performance Predictor using Data Analytics")
    st.caption("Frontend view for model outputs, business insights, and live prediction simulation.")

    selected_view = st.sidebar.radio("Select View", ["Dashboard", "Predict Employee"])

    if selected_view == "Dashboard":
        render_dashboard()
    else:
        render_prediction_form()


if __name__ == "__main__":
    main()
