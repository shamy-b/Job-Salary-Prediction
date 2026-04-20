# Job Salary Prediction

ML-powered salary prediction using XGBoost.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run training
Open and run `prediction.ipynb` in Jupyter/VS Code.

### 3. Launch Streamlit app
```bash
streamlit run app.py
```

## Files
- `prediction.ipynb` - Model training
- `app.py` - Streamlit web app
- `model.joblib` - Trained model
- `label_encoders.joblib` - Encoders for categorical features
- `feature_cols.joblib` - Feature column names

## Model Performance
- **Algorithm**: XGBoost Regressor
- **Features**: All 9 features (6 categorical + 3 numerical)
- **Train/Test Split**: 80/20
- **Early Stopping**: 50 rounds

## Deployment
The app runs on `http://localhost:8501` by default.
