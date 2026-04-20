# Job Salary Prediction

ML-powered salary prediction model with 98.11% accuracy using XGBoost and Streamlit web interface.

## Overview

Predict job salaries based on key features like job title, experience, education, skills, industry, company size, location, and remote work policy.

## Features

- **High Accuracy**: 98.11% R² score (XGBoost with Optuna tuning)
- **Feature Engineering**: 7 engineered features for better predictions
- **Interactive UI**: Streamlit web app with real-time predictions
- **Easy Deployment**: One-command launch

## Performance

| Metric | Value |
|--------|-------|
| R² Score | 0.9811 |
| RMSE | $5,129 |
| MAE | $4,109 |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the App
```bash
streamlit run app.py
```

### Retrain Model
```bash
python train_model.py
```

## Project Structure

```
Job-Salary-Prediction/
├── app.py                 # Streamlit web app
├── xgb_model.joblib       # Trained XGBoost model
├── label_encoders.joblib  # Categorical feature encoders
├── feature_cols.joblib   # Feature column names
├── education_map.joblib  # Education level encoding
├── remote_map.joblib     # Remote work encoding
├── unique_values.joblib  # Dropdown options for UI
├── train_model.py        # Model training script
├── prediction.ipynb      # Jupyter notebook
├── requirements.txt      # Python dependencies
├── job_salary_prediction_dataset.csv  # Training data
└── README.md            # This file
```

## Model Details

### Features Used (16 total)
- **Original (9)**: job_title, experience_years, education_level, skills_count, industry, company_size, location, remote_work, certifications
- **Engineered (7)**: experience_education, skills_per_year, location_industry, remote_impact, certifications_per_year

### Algorithm
- **Model**: XGBoost Regressor
- **Hyperparameter Tuning**: Optuna (20 trials)
- **Train/Test Split**: 80/20 (random_state=42)

### Hyperparameters
- n_estimators: 500-700
- learning_rate: 0.01-0.1
- max_depth: 4-8
- subsample: 0.7-0.9
- colsample_bytree: 0.7-0.9

## Web App Features

- Job title selection
- Experience years slider (0-25)
- Education level dropdown
- Skills count slider (0-20)
- Industry selection
- Company size selection
- Location selection
- Remote work policy
- Certifications slider (0-10)
- Real-time salary prediction
- Insight metrics (experience/skills bonus)

## Tech Stack

- Python 3.11+
- XGBoost
- Optuna (hyperparameter tuning)
- Streamlit (web UI)
- scikit-learn
- pandas
- numpy

## License

MIT License

## Author

Shamy B
