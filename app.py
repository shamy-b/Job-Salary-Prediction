import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Job Salary Predictor",
    page_icon="💼",
    layout="centered"
)

st.markdown("""
    <style>
    .main {
        background-color: #ffffff;
    }
    .stApp {
        background-color: #ffffff;
    }
    .title-text {
        font-size: 32px !important;
        font-weight: 600;
        color: #1a1a1a;
        text-align: center;
    }
    .subtitle-text {
        font-size: 16px !important;
        color: #666666;
        text-align: center;
        margin-bottom: 30px;
    }
    .success-text {
        font-size: 28px !important;
        font-weight: 600;
        color: #0f9d58;
    }
    .metric-label {
        font-size: 14px !important;
        color: #666666;
    }
    .metric-value {
        font-size: 20px !important;
        font-weight: 600;
    }
    div.stButton > button {
        width: 100%;
        background-color: #1a1a1a;
        color: white;
        border: none;
        padding: 12px;
        border-radius: 8px;
        font-size: 16px;
        font-weight: 500;
    }
    div.stButton > button:hover {
        background-color: #333333;
        color: white;
    }
    .divider {
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = joblib.load('xgb_model.joblib')
    label_encoders = joblib.load('label_encoders.joblib')
    feature_cols = joblib.load('feature_cols.joblib')
    education_map = joblib.load('education_map.joblib')
    remote_map = joblib.load('remote_map.joblib')
    unique_values = joblib.load('unique_values.joblib')
    return model, label_encoders, feature_cols, education_map, remote_map, unique_values

model, label_encoders, feature_cols, education_map, remote_map, unique_values = load_models()

categorical_cols = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work', 'location_industry']

st.markdown('<p class="title-text">Job Salary Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Enter your details below to predict your expected salary</p>', unsafe_allow_html=True)

st.markdown("### Your Details")

col1, col2 = st.columns(2)

with col1:
    job_title = st.selectbox("Job Title", unique_values['job_title'])
    experience_years = st.slider("Experience (Years)", 0, 25, 5, help="Years of professional experience")
    education_level = st.selectbox("Education Level", unique_values['education_level'])
    skills_count = st.slider("Skills Count", 0, 20, 5, help="Number of relevant skills")

with col2:
    industry = st.selectbox("Industry", unique_values['industry'])
    company_size = st.selectbox("Company Size", unique_values['company_size'])
    location = st.selectbox("Location", unique_values['location'])
    remote_work = st.selectbox("Work Style", unique_values['remote_work'])

certifications = st.slider("Certifications", 0, 10, 0, help="Number of professional certifications")

st.markdown("")

if st.button("Predict Salary"):
    education_enc = education_map[education_level]
    remote_enc = remote_map[remote_work]
    
    input_data = {
        'job_title': job_title,
        'education_level': education_level,
        'industry': industry,
        'company_size': company_size,
        'location': location,
        'remote_work': remote_work,
        'location_industry': location + '_' + industry,
        'experience_years': experience_years,
        'skills_count': skills_count,
        'certifications': certifications,
        'experience_education': experience_years * education_enc,
        'skills_per_year': skills_count / (experience_years + 1),
        'remote_impact': remote_enc * experience_years,
        'certifications_per_year': certifications / (experience_years + 1)
    }
    
    input_df = pd.DataFrame([input_data])
    
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform(input_df[col])
    
    prediction = model.predict(input_df[feature_cols])[0]
    
    st.markdown("---")
    st.markdown(f'<p class="success-text">Predicted Salary: ${prediction:,.2f}</p>', unsafe_allow_html=True)
    
    st.markdown("### Your Value Breakdown")
    
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        st.metric(
            label="Experience",
            value=f"+${experience_years * 1500:,}",
            delta=f"{experience_years} years"
        )
    with col_b:
        st.metric(
            label="Skills",
            value=f"+${skills_count * 500:,}",
            delta=f"{skills_count} skills"
        )
    with col_c:
        st.metric(
            label="Certifications",
            value=f"+${certifications * 800:,}",
            delta=f"{certifications} certs"
        )

st.markdown("---")
st.caption("Powered by Machine Learning")