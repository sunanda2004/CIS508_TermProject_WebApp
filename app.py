import streamlit as st
import pandas as pd
import joblib

st.title("Bank Marketing Term Project – Subscription Predictor")

st.write("""
This simple web app uses my final Logistic Regression model (C = 1.0)  
to predict whether a customer will subscribe to a term deposit.
""")

# Load the trained model
model = joblib.load("best_bank_model.pkl")

# --- User Inputs ---
st.header("Enter Customer Information")

age = st.number_input("Age:", min_value=18, max_value=100, value=30)

job = st.selectbox("Job:", [
    "admin.", "blue-collar", "entrepreneur", "housemaid", 
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed"
])

marital = st.selectbox("Marital Status:", ["single", "married", "divorced"])
education = st.selectbox("Education:", ["primary", "secondary", "tertiary"])
default = st.selectbox("Has credit in default?", ["no", "yes"])
balance = st.number_input("Account Balance:", value=1000)
housing = st.selectbox("Housing Loan?", ["no", "yes"])
loan = st.selectbox("Personal Loan?", ["no", "yes"])
contact = st.selectbox("Contact Type:", ["cellular", "telephone"])
month = st.selectbox("Month Contacted:", [
    "jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"
])
day = st.number_input("Day of Month:", min_value=1, max_value=31, value=15)
duration = st.number_input("Call Duration (seconds):", value=120)
campaign = st.number_input("Campaign Contacts (this client):", value=1)
pdays = st.number_input("Days Since Prior Contact (-1 means never):", value=-1)
previous = st.number_input("Previous Contacts:", value=0)
poutcome = st.selectbox("Previous Outcome:", ["unknown", "success", "failure"])

# When the user presses the button
if st.button("Predict"):
    # Put inputs into a single-row dataframe exactly like training data
    new_data = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day": day,
        "duration": duration,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    prediction = model.predict(new_data)[0]
    proba = model.predict_proba(new_data)[0][1]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"YES – The model predicts subscription probability of {proba:.2f}")
    else:
        st.error(f"NO – The model predicts subscription probability of {proba:.2f}")
