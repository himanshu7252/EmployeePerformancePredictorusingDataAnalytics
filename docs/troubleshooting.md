# Troubleshooting Guide

## 1) ModuleNotFoundError: No module named 'pandas' (or sklearn/seaborn)
Cause:
- Required dependencies are not installed in your active environment.
Solution:
- Activate virtual environment and run:
  pip install -r requirements.txt

## 2) python command not found
Cause:
- Python is not installed or not available in PATH.
Solution:
- Install Python 3.10+ and enable the Add Python to PATH option.
- On macOS/Linux, try python3 instead of python.

## 3) ValueError about unknown categories during prediction
Cause:
- New data has unseen categorical values.
Solution:
- This project uses OneHotEncoder(handle_unknown='ignore'), so it should not crash.
- Ensure column names are identical to training feature columns.

## 4) FileNotFoundError when saving outputs
Cause:
- Required directories do not exist.
Solution:
- Run main.py from project root.
- The script auto-creates directories in ensure_directories().

## 5) Very low accuracy
Cause:
- Synthetic data relationships may be too noisy or class distribution may be skewed.
Solution:
- Increase N_EMPLOYEES in config.
- Tune RandomForest hyperparameters.
- Re-check target leakage and feature quality.

## 6) Matplotlib figures not appearing
Cause:
- Running in headless or script mode.
Solution:
- The pipeline saves figures as PNG files in outputs/figures.
- Open images directly from the folder.

## 7) Git push rejected (authentication issues)
Cause:
- Missing GitHub authentication.
Solution:
- Configure Git credentials, or use GitHub CLI and PAT.
- Retry git push origin main after authentication.
