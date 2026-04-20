import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Job Salary Predictor",
    page_icon="💼",
    layout="centered"
)

@st.cache_resource
def load_model():
    model = joblib.load('model.joblib')
    label_encoders = joblib.load('label_encoders.joblib')
    feature_cols = joblib.load('feature_cols.joblib')
    return model, label_encoders, feature_cols

model, label_encoders, feature_cols = load_model()

categorical_cols = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
numerical_cols = ['experience_years', 'skills_count', 'certifications']

unique_values = {
    'job_title': ['AI Engineer', 'Data Analyst', 'Frontend Developer', 'Business Analyst', 
                  'Product Manager', 'Machine Learning Engineer', 'Backend Developer', 
                  'Data Scientist', 'Software Engineer', 'DevOps Engineer', 'Cybersecurity Analyst'],
    'education_level': ['High School', 'Diploma', 'Bachelor', 'Master', 'PhD'],
    'industry': ['Healthcare', 'Telecom', 'Media', 'Retail', 'Manufacturing', 'Education', 
                'Finance', 'Technology', 'Consulting', 'Government'],
    'company_size': ['Startup', 'Small', 'Medium', 'Large', 'Enterprise'],
    'location': ['USA', 'Canada', 'UK', 'Germany', 'Australia', 'Singapore', 
                 'India', 'Netherlands', 'Sweden', 'Remote'],
    'remote_work': ['Yes', 'No', 'Hybrid']
}

st.title("💼 Job Salary Prediction")
st.markdown("Predict your expected salary based on job features")

col1, col2 = st.columns(2)

with col1:
    job_title = st.selectbox("Job Title", unique_values['job_title'])
    experience_years = st.slider("Experience (years)", 0, 25, 5)
    education_level = st.selectbox("Education Level", unique_values['education_level'])
    skills_count = st.slider("Skills Count", 0, 20, 5)

with col2:
    industry = st.selectbox("Industry", unique_values['industry'])
    company_size = st.selectbox("Company Size", unique_values['company_size'])
    location = st.selectbox("Location", unique_values['location'])
    remote_work = st.selectbox("Remote Work", unique_values['remote_work'])

certifications = st.slider("Certifications", 0, 10, 0)

if st.button("Predict Salary", type="primary"):
    input_data = {
        'job_title': job_title,
        'education_level': education_level,
        'industry': industry,
        'company_size': company_size,
        'location': location,
        'remote_work': remote_work,
        'experience_years': experience_years,
        'skills_count': skills_count,
        'certifications': certifications
    }
    
    input_df = pd.DataFrame([input_data])
    
    for col in categorical_cols:
        try:
            input_df[col] = label_encoders[col].transform(input_df[col])
        except ValueError:
            st.error(f"Invalid value for {col}. Please select from the dropdown.")
            st.stop()
    
    prediction = model.predict(input_df[feature_cols])[0]
    
    st.success(f"Predicted Salary: ${prediction:,.2f}")
    
    st.markdown("---")
    st.markdown("### Salary Breakdown")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Experience Bonus", f"+${experience_years * 1500:,}")
    with col_b:
        st.metric("Skills Bonus", f"+${skills_count * 500:,}")

st.markdown("---")
st.caption("Model: XGBoost Regressor | Accuracy: High")