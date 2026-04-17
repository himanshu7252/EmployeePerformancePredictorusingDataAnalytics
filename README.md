# Employee Performance Predictor using Data Analytics

A complete, placement-ready data science project that simulates a real HR analytics use case.

This project predicts employee performance category (`Low`, `Medium`, `High`) using synthetic employee data and a machine learning pipeline.

## 1. Project Explanation

### What is Employee Performance Prediction?
Employee performance prediction is the process of using historical HR and work behavior data to estimate how an employee is likely to perform.

### Why companies need it
- HR teams use it to identify employees who need support early.
- Managers use it to allocate coaching and projects better.
- Business leaders use it to improve team productivity and retention.

### Typical business use cases
- Identify high performers for leadership tracks.
- Detect likely low performers for intervention plans.
- Support promotion and succession decisions.
- Plan training and development budgets.
- Improve employee retention through proactive action.

### Beginner explanation
Think of this as a "smart assistant" for HR. Instead of waiting for annual reviews, it uses employee signals like training hours, attendance, and manager feedback to estimate likely performance categories.

### Technical interview explanation
This is a supervised multiclass classification pipeline:
- Input features: demographic, role, work behavior, and engagement indicators.
- Target: `performance_category` with three classes (`Low`, `Medium`, `High`).
- Pipeline: data generation -> preprocessing -> feature engineering -> model training -> evaluation -> prediction -> insight extraction.
- Model: Random Forest classifier wrapped in sklearn Pipeline with ColumnTransformer.

### End-to-end workflow
`data -> preprocessing -> analysis -> model -> prediction -> insights -> HR decisions`

## 2. Tech Stack Options

| Option | Level | Tools | Models | Pros | Cons |
|---|---|---|---|---|---|
| Option A | Easy | Python, Pandas, Matplotlib, Scikit-learn | Logistic Regression, Decision Tree | Simple to learn and explain | Lower performance for complex patterns |
| Option B | Intermediate | Python, Pandas, Seaborn, Scikit-learn, Joblib | Random Forest, Gradient Boosting | Strong performance + still beginner-friendly | Slightly more concepts to understand |
| Option C | Advanced | Python, XGBoost/LightGBM, SHAP, Streamlit/FastAPI | XGBoost, ensemble stacking | Industry-level depth and explainability | Higher complexity and setup effort |

### Selected option for this project
**Option B (Intermediate)** is selected because it balances industry relevance and student friendliness.

## 3. Project Architecture

### Input
Employee-level records:
- age, department, role, salary, experience, training, absenteeism, feedback, engagement, etc.

### Processing
- Data cleaning
- Feature engineering
- Train/test split
- Preprocessing (scale + encode)
- Model training
- Evaluation

### Output
- Predicted performance category per employee
- HR insights report
- Visual analytics charts

### Text-based architecture diagram
```text
[ Synthetic HR Data Generator ]
              |
              v
[ Raw Dataset (data/raw/*.csv) ]
              |
              v
[ Cleaning + Missing Value Handling ]
              |
              v
[ Feature Engineering ]
              |
              v
[ Train/Test Split ]
              |
              v
[ Preprocessing Pipeline ] --> [ Random Forest Classifier ]
              |                          |
              v                          v
[ Model Evaluation ]              [ Saved Model (.joblib) ]
              |
              v
[ Predictions + HR Insights + Visual Dashboards ]
```

### Data flow summary
The synthetic generator creates realistic employee records. After cleaning and feature engineering, the model predicts employee performance. Predictions are then converted into business actions like training recommendations and risk alerts.

## 4. Implementation Plan (Phase-wise)

| Phase | What to do | Why | Expected output | Common mistakes |
|---|---|---|---|---|
| Phase 1: Setup | Create folders, environment, requirements | Clean structure and reproducibility | Ready project skeleton | Skipping virtual env |
| Phase 2: Data creation/loading | Generate synthetic HR dataset | No real HR data available | Raw CSV in `data/raw/` | Unrealistic feature ranges |
| Phase 3: Data cleaning | Handle missing values, duplicates, invalid values | Improve data quality | Clean CSV in `data/processed/` | Imputing without checking data type |
| Phase 4: EDA | Plot distributions, correlations, trends | Understand patterns before modeling | EDA charts in `outputs/figures/` | Ignoring class distribution |
| Phase 5: Feature engineering | Create derived features | Improve predictive power | Feature-engineered dataset | Leakage features included |
| Phase 6: Model building | Train Random Forest pipeline | Learn mapping from features to classes | Trained model file | Training without train/test split |
| Phase 7: Evaluation | Accuracy, precision, recall, F1, confusion matrix | Validate performance quality | Metrics JSON + confusion matrix | Looking at accuracy only |
| Phase 8: Insights | Convert outputs to HR actions | Business impact storytelling | Insight text report | Reporting numbers without recommendations |
| Phase 9: Visualization | Build final business visuals | Better communication to non-tech stakeholders | Department and performance charts | Too many cluttered charts |
| Phase 10: GitHub upload | Push code + screenshots + docs | Build public proof for placements | Portfolio-ready repository | Poor commit messages |

## 5. Folder Structure

```text
EmployeePerformancePredictorusingDataAnalytics/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- docs/
|   |-- interview_prep.md
|   |-- proof_building_strategy.md
|   |-- troubleshooting.md
|
|-- images/
|   |-- README.md
|
|-- models/
|
|-- notebooks/
|   |-- README.md
|
|-- outputs/
|   |-- figures/
|
|-- src/
|   |-- config.py
|   |-- data_generation.py
|   |-- preprocessing.py
|   |-- modeling.py
|   |-- visualization.py
|   |-- insights.py
|
|-- main.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

### Folder purpose
- `data/raw`: synthetic source datasets.
- `data/processed`: cleaned and feature-engineered datasets.
- `src`: reusable project modules.
- `models`: trained ML models.
- `outputs`: metrics, predictions, insight text, and figures.
- `docs`: interview, troubleshooting, and proof strategy documents.
- `images`: screenshot assets for GitHub profile and resume proof.

## 6. Installation Guide

### Prerequisites
- Python 3.10+
- Git
- VS Code (recommended)

### Windows setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Mac/Linux setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Full Project Code Overview

Complete working code is included in:
- `main.py` (orchestrates all 10 phases)
- `src/data_generation.py` (synthetic dataset simulation)
- `src/preprocessing.py` (cleaning, feature engineering, preprocessing pipeline)
- `src/modeling.py` (training, evaluation, persistence)
- `src/visualization.py` (all charts)
- `src/insights.py` (business insight report generation)
- `src/config.py` (paths, constants, feature lists)

## 8. Virtual Simulation (Real Company Style)

### Simulation logic
1. Generate realistic employee records with role and department behavior.
2. Compute latent performance score based on productivity and behavior signals.
3. Convert score to class labels (`Low`, `Medium`, `High`).
4. Train AI model to learn these relationships.
5. Predict future employee performance on unseen records.
6. Produce HR recommendations from prediction segments.

### What to capture as proof
- Dataset preview (top rows)
- Target class distribution chart
- Correlation heatmap
- Confusion matrix
- Sample predictions CSV
- HR insights text file
- GitHub repository page

## 9. How to Run Project

```bash
python main.py
```

### Run frontend to view outputs interactively

```bash
streamlit run streamlit_app.py
```

Open the local URL shown in terminal (typically http://localhost:8501).

### Expected outputs
- `data/raw/synthetic_employee_data.csv`
- `data/processed/clean_employee_data.csv`
- `data/processed/feature_engineered_data.csv`
- `models/employee_performance_model.joblib`
- `outputs/model_metrics.json`
- `outputs/sample_predictions.csv`
- `outputs/hr_insights.txt`
- `outputs/figures/*.png`

### Expected frontend screens
- Dashboard: model metrics, saved charts, sample predictions, and HR insight summary
- Predict Employee: form-based simulation with live model prediction and confidence scores

## 10. GitHub Upload Steps

### Recommended repository name
`employee-performance-predictor-analytics`

### Suggested repository description
"Industry-style ML project that predicts employee performance using synthetic HR analytics data, with end-to-end pipeline, visual insights, and interview-ready documentation."

### Suggested tags/topics
`python`, `machine-learning`, `hr-analytics`, `data-science`, `scikit-learn`, `employee-performance`, `portfolio-project`

### Git commands
```bash
git init
git add .
git commit -m "feat: build employee performance predictor end-to-end pipeline"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

### Good commit messages by milestone
- `chore: initialize project structure and dependencies`
- `feat: add synthetic employee dataset generator`
- `feat: implement preprocessing and feature engineering`
- `feat: train and evaluate random forest classifier`
- `docs: add README, interview prep, troubleshooting, and proof strategy`

## 11. Results Section Template

Add your run results after execution:
- Accuracy: `<fill from outputs/model_metrics.json>`
- Weighted F1: `<fill from outputs/model_metrics.json>`
- Key insight: `<example: Engineering has highest high-performer share>`

## 12. Proof Building Strategy

See detailed day-wise strategy in:
- `docs/proof_building_strategy.md`

## 13. Screenshots / Output Checklist

Capture and upload these in `images/`:
1. Dataset preview table
2. Target distribution plot
3. Correlation heatmap
4. Confusion matrix
5. Sample prediction output
6. Final metrics shown in terminal

## 14. Interview Preparation

See:
- `docs/interview_prep.md`

## 15. Future Improvements

- Replace synthetic data with anonymized real HR data.
- Add fairness and bias analysis across demographic groups.
- Build attrition prediction as a multi-model HR suite.
- Add explainability with SHAP feature contributions.
- Build interactive dashboard using Streamlit or Power BI.
- Create real-time scoring API using FastAPI.

## 16. Troubleshooting

See:
- `docs/troubleshooting.md`

## License

This project is for education and portfolio demonstration.
