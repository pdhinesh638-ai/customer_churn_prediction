import streamlit as st
import joblib


artifacts = joblib.load("customer_churn_model.pkl")

model = artifacts["model"]
scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]
numerical_columns = artifacts["numerical_columns"]


st.title("Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely to leave the company."
)

st.success("Machine Learning model loaded successfully!")
st.header("Enter Customer Details")

# Numerical inputs
tenure = st.number_input("Tenure (months)", 0, 72, 12)

MonthlyCharges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=50.0
)

TotalCharges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=600.0
)

SeniorCitizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)


gender = st.selectbox("Gender", ["Female", "Male"])

Partner = st.selectbox("Partner", ["Yes", "No"])

Dependents = st.selectbox("Dependents", ["Yes", "No"])

PhoneService = st.selectbox("Phone Service", ["Yes", "No"])

InternetService = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

Contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)
MultipleLines = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)

OnlineSecurity = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

OnlineBackup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

DeviceProtection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

TechSupport = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

StreamingTV = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

StreamingMovies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)
import pandas as pd

input_data = {
    "gender": gender,
    "SeniorCitizen": SeniorCitizen,
    "Partner": Partner,
    "Dependents": Dependents,
    "tenure": tenure,
    "PhoneService": PhoneService,
    "MultipleLines": MultipleLines,
    "InternetService": InternetService,
    "OnlineSecurity": OnlineSecurity,
    "OnlineBackup": OnlineBackup,
    "DeviceProtection": DeviceProtection,
    "TechSupport": TechSupport,
    "StreamingTV": StreamingTV,
    "StreamingMovies": StreamingMovies,
    "Contract": Contract,
    "PaperlessBilling": PaperlessBilling,
    "PaymentMethod": PaymentMethod,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges
}


encoded_data = {}

for column, value in input_data.items():

    if column in numerical_columns:
        encoded_data[column] = value

    else:
        for feature in feature_columns:
            prefix = column + "_"

            if feature.startswith(prefix):
                category = feature[len(prefix):]
                encoded_data[feature] = int(value == category)

# Arrange columns in the correct order
customer_df = pd.DataFrame([encoded_data])
customer_df = customer_df.reindex(
    columns=feature_columns,
    fill_value=0
)


customer_df[numerical_columns] = scaler.transform(
    customer_df[numerical_columns]
)


if st.button("Predict Churn"):

    prediction = model.predict(customer_df)[0]

    if prediction == 1:
        st.error("Customer is likely to leave!")
    else:
        st.success("Customer is likely to stay!")

        