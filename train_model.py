import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import optuna
import joblib
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("Loading data...")
df = pd.read_csv('job_salary_prediction_dataset.csv')
print(f"Dataset: {df.shape}")

education_map = {'High School': 1, 'Diploma': 2, 'Bachelor': 3, 'Master': 4, 'PhD': 5}
df['education_encoded'] = df['education_level'].map(education_map)
df['experience_education'] = df['experience_years'] * df['education_encoded']
df['skills_per_year'] = df['skills_count'] / (df['experience_years'] + 1)
df['location_industry'] = df['location'] + '_' + df['industry']
remote_map = {'No': 0, 'Hybrid': 1, 'Yes': 2}
df['remote_encoded'] = df['remote_work'].map(remote_map)
df['remote_impact'] = df['remote_encoded'] * df['experience_years']
df['certifications_per_year'] = df['certifications'] / (df['experience_years'] + 1)

categorical_cols = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work', 'location_industry']
numerical_cols = ['experience_years', 'skills_count', 'certifications', 'experience_education', 'skills_per_year', 'remote_impact', 'certifications_per_year']
label_encoders = {}
df_encoded = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le
feature_cols = categorical_cols + numerical_cols
X = df_encoded[feature_cols]
y = df_encoded['salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

print("\nRunning Optuna tuning (20 trials)...")
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 300, 700),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'max_depth': trial.suggest_int('max_depth', 4, 8),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 5),
        'subsample': trial.suggest_float('subsample', 0.7, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 0.5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 2.0),
        'random_state': 42,
        'n_jobs': -1,
        'early_stopping_rounds': 50
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    return np.sqrt(mean_squared_error(y_test, model.predict(X_test)))

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=20)
print(f"Best RMSE: {study.best_value:,.2f}")

best_params = study.best_params.copy()
best_params['random_state'] = 42
best_params['n_jobs'] = -1
best_params['early_stopping_rounds'] = 50

model = xgb.XGBRegressor(**best_params)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)
pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("\n" + "="*50)
print("MODEL PERFORMANCE")
print("="*50)
print(f"RMSE: ${rmse:,.2f}")
print(f"MAE:  ${mae:,.2f}")
print(f"R2:   {r2:.4f}")
print("="*50)

joblib.dump(model, 'xgb_model.joblib')
joblib.dump(label_encoders, 'label_encoders.joblib')
joblib.dump(feature_cols, 'feature_cols.joblib')
joblib.dump(education_map, 'education_map.joblib')
joblib.dump(remote_map, 'remote_map.joblib')
unique_values = {
    'job_title': list(df['job_title'].unique()),
    'education_level': list(df['education_level'].unique()),
    'industry': list(df['industry'].unique()),
    'company_size': list(df['company_size'].unique()),
    'location': list(df['location'].unique()),
    'remote_work': ['Yes', 'No', 'Hybrid']
}
joblib.dump(unique_values, 'unique_values.joblib')
print("\nModel saved!")